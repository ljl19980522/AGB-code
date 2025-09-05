library(terra)
library(tools)
library(readxl)
library(ranger)
library(xgboost)
library(catboost)
library(e1071)
library(caret)
library(doParallel)  # 用于并行计算

# 影像存储路径
prefix <- 'D:/Mapping_New'

# Sentinel-2 图幅列表
tile_list <- c('48RWT', '48RWU', '48RXS', '48RXT', '48RXU', '48RYS', '48RYT', '48RYU', '48RYV', '49RBM', 
               '49RBN_New', '49RBP', '49RBQ', '49RCM', '49RCN', '49RCP', '49RCQ', '49RDQ', '49SBR', '49SCR', '49SCR_New')

# 读取训练数据
train_data <- read_xlsx('E:/AGB/Data/train_data_0806_select_feature_60%.xlsx')
train_data <- as.data.frame(train_data)
feature_name <- colnames(train_data)
feature_name <- feature_name[2:21]  # 假设AGB_d是第一列

# 设置并行计算
cl <- makeCluster(detectCores() - 1)
registerDoParallel(cl)

# 设置5折交叉验证
set.seed(123)
folds <- createFolds(train_data$AGB_d, k = 5)  # 使用AGB_d作为目标变量

# 存储各折模型和元模型
models_list <- list()
meta_models_list <- list()

# 5折交叉验证训练
for (fold in 1:5) {
  cat("正在训练第", fold, "折模型...\n")
  
  # 划分训练集和验证集
  train_idx <- unlist(folds[-fold])
  valid_idx <- folds[[fold]]
  
  train_fold <- train_data[train_idx, ]
  valid_fold <- train_data[valid_idx, ]
  
  # 分离特征和目标变量(AGB_d)
  X_train <- train_fold[, feature_name]
  y_train <- train_fold$AGB_d
  X_valid <- valid_fold[, feature_name]
  y_valid <- valid_fold$AGB_d
  
  # 1. 训练随机森林模型
  cat("  训练随机森林模型...\n")
  rf_model <- ranger(AGB_d ~ ., data = data.frame(AGB_d = y_train, X_train), 
                     num.trees = 300, mtry = 3, verbose = FALSE)
  
  # 2. 训练XGBoost模型
  cat("  训练XGBoost模型...\n")
  xgb_model <- xgboost(data = as.matrix(X_train), label = y_train,
                       nrounds = 100, max_depth = 3, eta = 0.1,
                       objective = "reg:squarederror", verbose = 0)
  
  # 3. 训练CatBoost模型
  cat("  训练CatBoost模型...\n")
  catboost_train <- catboost.load_pool(data = X_train, label = y_train)
  catboost_valid <- catboost.load_pool(data = X_valid, label = y_valid)
  
  catboost_model <- catboost.train(catboost_train, catboost_valid,
                                   params = list(
                                     iterations = 600,
                                     depth = 6,
                                     learning_rate = 0.01,
                                     verbose = FALSE))
  
  # 4. 训练SVM模型
  cat("  训练SVM模型...\n")
  svm_model <- svm(AGB_d ~ ., data = data.frame(AGB_d = y_train, X_train),
                   kernel = "radial", cost = 10, gamma = 0.1,
                   scale = TRUE, type = "eps-regression")
  
  # 生成元特征(基础模型预测值)
  cat("  生成元特征...\n")
  rf_pred <- predict(rf_model, X_valid)$predictions
  xgb_pred <- predict(xgb_model, as.matrix(X_valid))
  catboost_pred <- catboost.predict(catboost_model, catboost.load_pool(X_valid))
  svm_pred <- predict(svm_model, X_valid)
  
  # 创建元训练数据
  ensemble_data <- data.frame(
    rf_pred = rf_pred,
    xgb_pred = xgb_pred,
    catboost_pred = catboost_pred,
    svm_pred = svm_pred,
    AGB_d = y_valid  # 使用AGB_d作为目标
  )
  
  # 使用caret训练岭回归元模型
  cat("  训练岭回归元模型...\n")
  ctrl <- trainControl(method = "cv", number = 5, verboseIter = FALSE)
  
  # 设置岭回归参数网格
  ridge_grid <- expand.grid(
    lambda = 10^seq(-3, 3, length = 20)  # 正则化参数范围
  )
  
  meta_model <- train(AGB_d ~ ., 
                      data = ensemble_data,
                      method = "ridge",
                      tuneGrid = ridge_grid,
                      trControl = ctrl,
                      preProcess = c("center", "scale"))
  
  # 保存当前折的模型
  models_list[[fold]] <- list(
    rf_model = rf_model,
    xgb_model = xgb_model,
    catboost_model = catboost_model,
    svm_model = svm_model
  )
  
  meta_models_list[[fold]] <- meta_model
  
  cat("完成第", fold, "折训练. 最佳岭回归参数: lambda =", meta_model$bestTune$lambda, "\n")
}

# 停止并行计算
stopCluster(cl)

# 处理每个图幅
for (i in 1:length(tile_list)) {
  file_path <- file.path(prefix, tile_list[[i]])
  
  # 获取所有tif文件
  tif_files <- list.files(file_path, pattern = '\\.tif$', full.names = TRUE)
  
  # 创建空数据框存储像素值
  all_data <- data.frame(matrix(as.numeric(), nrow = 10980 * 10980, ncol = length(tif_files)))
  
  # 读取每个tif文件并转换为列数据
  for (j in 1:length(tif_files)) {
    img <- rast(tif_files[j])
    img[is.na(img) | is.infinite(img)] <- 0
    img_vector <- as.vector(values(img))
    all_data[, j] <- img_vector
    colnames(all_data)[j] <- file_path_sans_ext(basename(tif_files[j]))
  }
  
  print(paste0('已完成读取', tile_list[[i]], '的特征栅格数据，准备进行预测'))
  
  # 处理Sentinel-2反射率波段
  reflectance_bands <- c('B11', 'B12', 'B2', 'B3', 'B4', 'B5')
  for (band in reflectance_bands) {
    if (band %in% colnames(all_data)) {
      all_data[[band]] <- all_data[[band]] / 10000
    }
  }
  
  # 确保数据结构一致
  all_data$Elevation <- as.numeric(all_data$Elevation)
  names(all_data) <- feature_name
  
  # 设置处理块大小
  n_rows <- nrow(all_data)
  chunk_size <- floor(n_rows / 10)
  
  # 创建矩阵存储5折预测结果
  final_predictions <- matrix(0, nrow = n_rows, ncol = 5)
  
  # 使用各折模型进行预测
  for (fold in 1:5) {
    cat("使用第", fold, "折模型进行预测...\n")
    
    models <- models_list[[fold]]
    meta_model <- meta_models_list[[fold]]
    
    # 创建矩阵存储基础模型预测结果
    base_predictions <- matrix(0, nrow = n_rows, ncol = 4)
    
    # 分块预测 - 获取所有基础模型预测
    for (k in 1:10) {
      start <- (k - 1) * chunk_size + 1
      end <- min(k * chunk_size, n_rows)
      
      if (start > n_rows) break
      
      chunk_data <- all_data[start:end, , drop = FALSE]
      
      # 随机森林预测
      rf_pred <- predict(models$rf_model, chunk_data)$predictions
      base_predictions[start:end, 1] <- rf_pred
      
      # XGBoost预测
      xgb_pred <- predict(models$xgb_model, as.matrix(chunk_data))
      base_predictions[start:end, 2] <- xgb_pred
      
      # CatBoost预测
      catboost_data <- catboost.load_pool(chunk_data)
      catboost_pred <- catboost.predict(models$catboost_model, catboost_data)
      base_predictions[start:end, 3] <- catboost_pred
      
      # SVM预测
      svm_pred <- predict(models$svm_model, chunk_data)
      base_predictions[start:end, 4] <- svm_pred
      
      if (k %% 2 == 0) {
        cat(paste0('  已完成基础模型预测至行', end, '\n'))
      }
    }
    
    # 使用训练好的岭回归元模型进行预测
    cat("  开始岭回归元模型预测...\n")
    
    # 分块岭回归元模型预测
    ridge_predictions <- vector(mode = 'numeric', length = n_rows)
    
    for (k in 1:10) {
      start <- (k - 1) * chunk_size + 1
      end <- min(k * chunk_size, n_rows)
      
      if (start > n_rows) break
      
      # 准备元特征数据
      meta_features <- data.frame(
        rf_pred = base_predictions[start:end, 1],
        xgb_pred = base_predictions[start:end, 2],
        catboost_pred = base_predictions[start:end, 3],
        svm_pred = base_predictions[start:end, 4]
      )
      
      # 使用caret训练的岭回归元模型进行预测
      ridge_pred <- predict(meta_model, newdata = meta_features)
      ridge_predictions[start:end] <- ridge_pred
      
      if (k %% 2 == 0) {
        cat(paste0('  已完成岭回归元模型预测至行', end, '\n'))
      }
    }
    
    # 存储当前折的预测结果
    final_predictions[, fold] <- ridge_predictions
    
    cat("完成第", fold, "折预测\n")
  }
  
  # 计算5折预测的平均值
  ensemble_prediction <- rowMeans(final_predictions)
  
  # 计算不确定性(RMSE) - 每个像素5折预测的标准差
  uncertainty_rmse <- apply(final_predictions, 1, function(row_predictions) {
    sqrt(mean((row_predictions - mean(row_predictions))^2))
  })
  
  # 将预测结果转换为矩阵
  prediction_matrix <- matrix(ensemble_prediction, nrow = 10980, ncol = 10980, byrow = TRUE)
  
  # 将不确定性结果转换为矩阵
  uncertainty_matrix <- matrix(uncertainty_rmse, nrow = 10980, ncol = 10980, byrow = TRUE)
  
  # 从原始影像获取空间信息
  original_raster <- rast(tif_files[15])
  
  # 将矩阵转换为SpatRaster
  prediction_raster <- rast(prediction_matrix, crs = crs(original_raster), extent = ext(original_raster))
  uncertainty_raster <- rast(uncertainty_matrix, crs = crs(original_raster), extent = ext(original_raster))
  
  # 设置保存路径
  save_pred_tif <- file.path('D:/Mapping_New/CK', paste0(tile_list[[i]], '_5fold_caret_ridge.tif'))
  save_uncertainty_tif <- file.path('D:/Mapping_New/CK', paste0(tile_list[[i]], '_5fold_uncertainty.tif'))
  
  # 保存预测结果和不确定性结果
  writeRaster(prediction_raster, filename = save_pred_tif, overwrite = TRUE)
  writeRaster(uncertainty_raster, filename = save_uncertainty_tif, overwrite = TRUE)
  
  print(paste0('已完成', tile_list[[i]], '的5折集成AGB制图和不确定性分析'))
  
  # 清理内存
  rm(all_data, base_predictions, final_predictions, ensemble_prediction, 
     uncertainty_rmse, prediction_matrix, uncertainty_matrix, 
     prediction_raster, uncertainty_raster)
  gc()
}

print('已完成所有图幅的5折交叉验证集成AGB制图和不确定性分析')
