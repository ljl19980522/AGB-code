library(terra)
library(tools)
library(readxl)
library(ranger)
library(caret)

# 影像存储路径
prefix <- 'D:/Mapping_New'

# Sentinel-2 
tile_list <- c('48RWT', '48RWU', '48RXS', '48RXT', '48RXU', '48RYS', '48RYT', '48RYU', '48RYV', '49RBM', 
               '49RBN', '49RBN1', '49RBP', '49RBQ', '49RCM', '49RCN', '49RCP', '49RCQ', '49RDQ', '49SBR', '49SCR', '49SCR1')

# 获得特征名
train_data <- read_xlsx('E:/项目/01 AGB-刘金莲/12 论文返修/train_data_0722_select_feature_60%.xlsx')
train_data <- as.data.frame(train_data)
feature_name <- colnames(train_data)
feature_name <- feature_name[2:25]

# 加载训练好的模型获取参数
RF_Model_ranger <- readRDS('E:/项目/01 AGB-刘金莲/12 论文返修/randomforest_Model_60%.rds')

# 创建5折交叉验证模型
set.seed(123)  # 确保可重复性
folds <- createFolds(1:nrow(train_data), k = 5)
cv_models <- list()

# 训练5折交叉验证模型
for (fold in 1:5) {
  train_indices <- unlist(folds[-fold])
  test_indices <- folds[[fold]]
  
  train_fold <- train_data[train_indices, ]
  test_fold <- train_data[test_indices, ]
  
  # 使用与主模型相同的参数
  cv_model <- ranger(
    formula = AGB_d ~ .,
    data = train_fold[, c("AGB_d", feature_name)],
    num.trees = RF_Model_ranger$num.trees,
    mtry = RF_Model_ranger$mtry,
    min.node.size = RF_Model_ranger$min.node.size,
    importance = "none",
    verbose = FALSE
  )
  
  cv_models[[fold]] <- cv_model
  print(paste0("完成第", fold, "折交叉验证模型训练"))
}

# 循环处理每个tile
for (i in 1:length(tile_list)) {
  
  file_path <- file.path(prefix, tile_list[[i]])
  
  # 获取所有tif影像的文件名
  tif_files <- list.files(file_path, pattern = '\\.tif$', full.names = TRUE)
  
  # 创建一个空的dataframe用于存储所有影像的像素值
  all_data <- data.frame(matrix(as.numeric(), nrow = 10980 * 10980, ncol = length(tif_files)))
  
  # 循环读取每个tif影像并将其转换为一列数据
  for (j in 1:length(tif_files)) {
    # 读取tif影像
    img <- rast(tif_files[j])
    
    # 将影像的NA值和Inf值赋值为0
    img[is.na(img) | is.infinite(img)] <- 0
    
    # 将影像转换为向量
    img_vector <- as.vector(values(img))
    
    # 将向量添加到dataframe中
    all_data[, j] <- img_vector
    
    # 设置列名为文件名（去除.tif扩展名）
    colnames(all_data)[j] <- file_path_sans_ext(basename(tif_files[j]))
  }
  
  print(paste0('已读取完', tile_list[[i]], '的特征栅格数据，准备预测'))
  
  # 处理Sentinel-2的原始波段反射率
  
  all_data$B11 <- all_data$B11 / 10000
  all_data$B12 <- all_data$B12 / 10000
  all_data$B2 <- all_data$B2 / 10000
  all_data$B3 <- all_data$B3 / 10000
  all_data$B4 <- all_data$B4 / 10000
  all_data$B5 <- all_data$B5 / 10000
  
  # 确保和训练数据的数据结构一致
  all_data$Elevation <- as.numeric(all_data$Elevation)
  
  # 确保和训练数据的特征名称一致
  names(all_data) <- feature_name
  
  # 设置处理块的大小
  n_rows <- nrow(all_data)
  chunk_size <- n_rows / 10
  
  # 创建用于存储预测结果的矩阵（5次预测）
  cv_predictions_matrix <- matrix(0, nrow = n_rows, ncol = 5)
  
  # 分块处理
  for (k in 1:10) {
    start <- (k - 1) * chunk_size + 1
    end <- k * chunk_size
    
    # 获取当前块的数据
    chunk_data <- all_data[start:end, , drop = FALSE]
    
    # 使用5折交叉验证模型进行5次预测
    for (fold in 1:5) {
      cv_pred <- predict(cv_models[[fold]], chunk_data)$predictions
      cv_predictions_matrix[start:end, fold] <- cv_pred
    }
    
    print(paste0('完成第', end, '行预测, 共', n_rows, '行'))
  }
  
  # 计算5次预测的平均值作为最终AGB
  agb_predictions <- rowMeans(cv_predictions_matrix)
  
  # 计算每个像素的RMSE（5次预测值与平均值的RMSE）
  rmse_values <- apply(cv_predictions_matrix, 1, function(row_predictions) {
    sqrt(mean((row_predictions - mean(row_predictions))^2))
  })
  
  # 计算平均AGB估计值（整个影像的平均值）
  uncertainty <- rmse_values
  # 获取原始影像的空间信息
  original_raster <- rast(tif_files[15])
  
  # 保存AGB预测结果（5次平均值）
  agb_matrix <- matrix(agb_predictions, nrow = 10980, ncol = 10980, byrow = TRUE)
  agb_raster <- rast(agb_matrix, crs = crs(original_raster), extent = ext(original_raster))
  save_agb_tif <- file.path('D:/Mapping_New/CK', paste0(tile_list[[i]], '_AGB_5fold_mean.tif'))
  writeRaster(agb_raster, filename = save_agb_tif, overwrite = TRUE)
  
  # 保存不确定性结果
  uncertainty_matrix <- matrix(uncertainty, nrow = 10980, ncol = 10980, byrow = TRUE)
  uncertainty_raster <- rast(uncertainty_matrix, crs = crs(original_raster), extent = ext(original_raster))
  save_uncertainty_tif <- file.path('D:/Mapping_New/CK', paste0(tile_list[[i]], '_Uncertainty_5fold.tif'))
  writeRaster(uncertainty_raster, filename = save_uncertainty_tif, overwrite = TRUE)
  
  # 保存RMSE值（每个像素5次预测值与平均值的RMSE）
  #rmse_matrix <- matrix(rmse_values, nrow = 10980, ncol = 10980, byrow = TRUE)
  # rmse_raster <- rast(rmse_matrix, crs = crs(original_raster), extent = ext(original_raster))
  #save_rmse_tif <- file.path('D:/Mapping_New/CK', paste0(tile_list[[i]], '_RMSE_5fold.tif'))
  # writeRaster(rmse_raster, filename = save_rmse_tif, overwrite = TRUE)
  
  # 可选：保存5次单独的预测结果
  #for (fold in 1:5) {
  #  fold_matrix <- matrix(cv_predictions_matrix[, fold], nrow = 10980, ncol = 10980, byrow = TRUE)
  #   fold_raster <- rast(fold_matrix, crs = crs(original_raster), extent = ext(original_raster))
  #  save_fold_tif <- file.path('D:/Mapping_New/CK', paste0(tile_list[[i]], '_AGB_fold', fold, '.tif'))
  #  writeRaster(fold_raster, filename = save_fold_tif, overwrite = TRUE)
  # }
  
  # 输出统计信息
  print(paste0('完成', tile_list[[i]], '的5折交叉验证AGB Mapping和不确定度计算'))
 
  
  rm(all_data, agb_matrix, agb_raster, uncertainty_matrix, uncertainty_raster, 
     rmse_matrix, rmse_raster, cv_predictions_matrix)
}

print('完成所有Tile的5折交叉验证AGB Mapping和不确定度计算')