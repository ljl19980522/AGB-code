library(readxl)
library(caret)
library(ranger)
library(xgboost)
library(writexl)
library(e1071)
library(catboost)
library(glmnet)  # 新增glmnet包用于岭回归
library(progress)

# 读取数据
data <- read_xlsx('E:/项目/01 AGB-刘金莲/12 论文返修/训练文件/train_data_0722_select_feature_60% - 1.xlsx')

# 特征选择
feature <- colnames(data)
feature <- feature[2:21]

# 划分特征和目标变量
x <- data[, feature]
y <- data$AGB_d

# 将数据分为80%训练集和20%测试集
set.seed(123)
train_index <- createDataPartition(y, p = 0.8, list = FALSE)
x_train_all <- x[train_index, ]
x_test_all <- x[-train_index, ]
y_train_all <- y[train_index]
y_test_all <- y[-train_index]

# 初始化结果列表
results_rf <- data.frame(R2 = numeric(), RMSE = numeric(), RMSE_perc = numeric(), MAE = numeric())
results_xgb <- data.frame(R2 = numeric(), RMSE = numeric(), RMSE_perc = numeric(), MAE = numeric())
results_catboost <- data.frame(R2 = numeric(), RMSE = numeric(), RMSE_perc = numeric(), MAE = numeric())
results_svm <- data.frame(R2 = numeric(), RMSE = numeric(), RMSE_perc = numeric(), MAE = numeric())
results_ridge <- data.frame(R2 = numeric(), RMSE = numeric(), RMSE_perc = numeric(), MAE = numeric())  # KNN改为Ridge

# 创建进度条
pb <- progress_bar$new(
  format = " 完成 [:bar] :percent 耗时: :elapsed 剩余: :eta",
  total = 100 * 5,
  clear = FALSE, 
  width = 60
)

# 存储所有交叉验证预测结果（用于最终岭回归元模型训练）
all_predictions <- data.frame(
  y = rep(NA, nrow(x_train_all)),
  rf_pred = rep(NA, nrow(x_train_all)), 
  xgb_pred = rep(NA, nrow(x_train_all)), 
  catboost_pred = rep(NA, nrow(x_train_all)),
  svm_pred = rep(NA, nrow(x_train_all))
)

# 重复 100 次五折交叉验证
for (i in 1:100) {
  set.seed(123 + i)
  folds <- createFolds(y_train_all, k = 5)
  results_temp <- data.frame(Model = character(), R2 = numeric(), RMSE = numeric(), MAE = numeric())
  predictions <- data.frame(y = y_train_all, 
                            rf_pred = rep(NA, nrow(x_train_all)), 
                            xgb_pred = rep(NA, nrow(x_train_all)), 
                            catboost_pred = rep(NA, nrow(x_train_all)),
                            svm_pred = rep(NA, nrow(x_train_all)))
  
  for (j in 1:5) {
    pb$tick()
    index <- folds[[j]]
    x_train <- x_train_all[-index, ]
    x_valid <- x_train_all[index, ]
    y_train <- y_train_all[-index]
    y_valid <- y_train_all[index]
    
    # 训练基模型
    model_rf <- ranger(y_train ~ ., data = data.frame(x_train, y_train), num.trees = 300, mtry = 3)
    predictions[index, 'rf_pred'] <- predict(model_rf, x_valid)$predictions
    
    model_xgb <- xgboost(data = as.matrix(x_train), label = y_train, eta=0.1, nrounds = 100, max_depth= 3)
    predictions[index, 'xgb_pred'] <- predict(model_xgb, as.matrix(x_valid))
    
    train_pool <- catboost.load_pool(data = x_train, label = y_train)
    valid_pool <- catboost.load_pool(data = x_valid, label = y_valid)
    model_catboost <- catboost.train(train_pool, NULL, list(iterations = 600, depth = 6, learning_rate = 0.01))
    predictions[index, 'catboost_pred'] <- catboost.predict(model_catboost, valid_pool)
    
    model_svm <- svm(x_train, y_train, kernel = "radial", cost=10, gamma=0.01)
    predictions[index, 'svm_pred'] <- predict(model_svm, x_valid)
    
    # 准备元特征并训练岭回归模型
    meta_features <- data.frame(
      rf_pred = predictions$rf_pred[index],
      xgb_pred = predictions$xgb_pred[index],
      catboost_pred = predictions$catboost_pred[index],
      svm_pred = predictions$svm_pred[index]
    )
    
    # 训练岭回归元模型（使用交叉验证选择最佳lambda）
    model_ridge <- train(
      y_valid ~ .,
      data = data.frame(meta_features, y_valid),
      method = "glmnet",
      tuneGrid = expand.grid(alpha = 0, lambda = 10^seq(-3, 3, length = 50)),
      trControl = trainControl(method = "cv", number = 5)
    )
    ridge_pred <- predict(model_ridge, meta_features)
    
    # 计算性能指标
    r2_rf <- R2(predictions$rf_pred[index], y_valid)
    rmse_rf <- RMSE(predictions$rf_pred[index], y_valid)
    mae_rf <- MAE(predictions$rf_pred[index], y_valid)
    
    r2_xgb <- R2(predictions$xgb_pred[index], y_valid)
    rmse_xgb <- RMSE(predictions$xgb_pred[index], y_valid)
    mae_xgb <- MAE(predictions$xgb_pred[index], y_valid)
    
    r2_catboost <- R2(predictions$catboost_pred[index], y_valid)
    rmse_catboost <- RMSE(predictions$catboost_pred[index], y_valid)
    mae_catboost <- MAE(predictions$catboost_pred[index], y_valid)
    
    r2_svm <- R2(predictions$svm_pred[index], y_valid)
    rmse_svm <- RMSE(predictions$svm_pred[index], y_valid)
    mae_svm <- MAE(predictions$svm_pred[index], y_valid)
    
    r2_ridge <- R2(ridge_pred, y_valid)
    rmse_ridge <- RMSE(ridge_pred, y_valid)
    mae_ridge <- MAE(ridge_pred, y_valid)
    
    # 记录结果
    results_temp <- rbind(results_temp, 
                          data.frame(Model = 'Random Forest', R2 = r2_rf, RMSE = rmse_rf, MAE = mae_rf),
                          data.frame(Model = 'XGBoost', R2 = r2_xgb, RMSE = rmse_xgb, MAE = mae_xgb),
                          data.frame(Model = 'CatBoost', R2 = r2_catboost, RMSE = rmse_catboost, MAE = mae_catboost),
                          data.frame(Model = 'SVM', R2 = r2_svm, RMSE = rmse_svm, MAE = mae_svm),
                          data.frame(Model = 'Ridge', R2 = r2_ridge, RMSE = rmse_ridge, MAE = mae_ridge))
  }
  
  # 累积预测结果
  all_predictions$y <- y_train_all
  all_predictions$rf_pred <- ifelse(is.na(all_predictions$rf_pred), predictions$rf_pred, 
                                    (all_predictions$rf_pred * (i-1) + predictions$rf_pred) / i)
  all_predictions$xgb_pred <- ifelse(is.na(all_predictions$xgb_pred), predictions$xgb_pred, 
                                     (all_predictions$xgb_pred * (i-1) + predictions$xgb_pred) / i)
  all_predictions$catboost_pred <- ifelse(is.na(all_predictions$catboost_pred), predictions$catboost_pred, 
                                          (all_predictions$catboost_pred * (i-1) + predictions$catboost_pred) / i)
  all_predictions$svm_pred <- ifelse(is.na(all_predictions$svm_pred), predictions$svm_pred, 
                                     (all_predictions$svm_pred * (i-1) + predictions$svm_pred) / i)
  
  # 更新结果
  results_rf <- rbind(results_rf, data.frame(R2 = mean(results_temp$R2[results_temp$Model == 'Random Forest']),
                                             RMSE = mean(results_temp$RMSE[results_temp$Model == 'Random Forest']),
                                             RMSE_perc = mean(results_temp$RMSE[results_temp$Model == 'Random Forest'] / mean(y_train_all)),
                                             MAE = mean(results_temp$MAE[results_temp$Model == 'Random Forest'])))
  
  results_xgb <- rbind(results_xgb, data.frame(R2 = mean(results_temp$R2[results_temp$Model == 'XGBoost']),
                                               RMSE = mean(results_temp$RMSE[results_temp$Model == 'XGBoost']),
                                               RMSE_perc = mean(results_temp$RMSE[results_temp$Model == 'XGBoost'] / mean(y_train_all)),
                                               MAE = mean(results_temp$MAE[results_temp$Model == 'XGBoost'])))
  
  results_catboost <- rbind(results_catboost, data.frame(R2 = mean(results_temp$R2[results_temp$Model == 'CatBoost']),
                                                         RMSE = mean(results_temp$RMSE[results_temp$Model == 'CatBoost']),
                                                         RMSE_perc = mean(results_temp$RMSE[results_temp$Model == 'CatBoost'] / mean(y_train_all)),
                                                         MAE = mean(results_temp$MAE[results_temp$Model == 'CatBoost'])))
  
  results_svm <- rbind(results_svm, data.frame(R2 = mean(results_temp$R2[results_temp$Model == 'SVM']),
                                               RMSE = mean(results_temp$RMSE[results_temp$Model == 'SVM']),
                                               RMSE_perc = mean(results_temp$RMSE[results_temp$Model == 'SVM'] / mean(y_train_all)),
                                               MAE = mean(results_temp$MAE[results_temp$Model == 'SVM'])))
  
  results_ridge <- rbind(results_ridge, data.frame(R2 = mean(results_temp$R2[results_temp$Model == 'Ridge']),
                                                   RMSE = mean(results_temp$RMSE[results_temp$Model == 'Ridge']),
                                                   RMSE_perc = mean(results_temp$RMSE[results_temp$Model == 'Ridge'] / mean(y_train_all)),
                                                   MAE = mean(results_temp$MAE[results_temp$Model == 'Ridge'])))
  
  cat(sprintf("第%d次迭代完成\n", i))
}

# 最终测试集验证
cat("正在进行最终测试集验证...\n")

# 训练最终基模型
final_rf <- ranger(y_train_all ~ ., data = data.frame(x_train_all, y_train_all), num.trees = 300, mtry = 3)
rf_test_pred <- predict(final_rf, x_test_all)$predictions

final_xgb <- xgboost(data = as.matrix(x_train_all), label = y_train_all, eta=0.1, nrounds = 100, max_depth= 3)
xgb_test_pred <- predict(final_xgb, as.matrix(x_test_all))

train_pool_final <- catboost.load_pool(data = x_train_all, label = y_train_all)
test_pool_final <- catboost.load_pool(data = x_test_all, label = y_test_all)
final_catboost <- catboost.train(train_pool_final, NULL, list(iterations = 600, depth = 6, learning_rate = 0.01))
catboost_test_pred <- catboost.predict(final_catboost, test_pool_final)

final_svm <- svm(x_train_all, y_train_all, kernel = "radial", cost=10, gamma=0.01)
svm_test_pred <- predict(final_svm, x_test_all)

# 训练最终的岭回归元模型
final_ridge <- train(
  y ~ .,
  data = all_predictions,
  method = "glmnet",
  tuneGrid = expand.grid(alpha = 0, lambda = 10^seq(-3, 3, length = 50)),
  trControl = trainControl(method = "cv", number = 5)
)

meta_features_test <- data.frame(
  rf_pred = rf_test_pred,
  xgb_pred = xgb_test_pred,
  catboost_pred = catboost_test_pred,
  svm_pred = svm_test_pred
)

ridge_test_pred <- predict(final_ridge, meta_features_test)

# 计算测试指标
test_results <- data.frame(
  rf_r2 = R2(rf_test_pred, y_test_all), rf_rmse = RMSE(rf_test_pred, y_test_all), rf_mae = MAE(rf_test_pred, y_test_all),
  xgb_r2 = R2(xgb_test_pred, y_test_all), xgb_rmse = RMSE(xgb_test_pred, y_test_all), xgb_mae = MAE(xgb_test_pred, y_test_all),
  catboost_r2 = R2(catboost_test_pred, y_test_all), catboost_rmse = RMSE(catboost_test_pred, y_test_all), catboost_mae = MAE(catboost_test_pred, y_test_all),
  svm_r2 = R2(svm_test_pred, y_test_all), svm_rmse = RMSE(svm_test_pred, y_test_all), svm_mae = MAE(svm_test_pred, y_test_all),
  ridge_r2 = R2(ridge_test_pred, y_test_all), ridge_rmse = RMSE(ridge_test_pred, y_test_all), ridge_mae = MAE(ridge_test_pred, y_test_all)  # KNN改为Ridge
)

# 输出结果
print("交叉验证结果:")
print(list(
  RandomForest = colMeans(results_rf),
  XGBoost = colMeans(results_xgb),
  CatBoost = colMeans(results_catboost),
  SVM = colMeans(results_svm),
  Ridge = colMeans(results_ridge)  # KNN改为Ridge
))

print("测试集验证结果:")
print(test_results)

# 保存结果（修改文件名中的KNN为Ridge）
write_xlsx(results_rf, 'E:/项目/01 AGB-刘金莲/12 论文返修/结果/RandomForest_results_AGB-20-Ridge-new.xlsx') 
write_xlsx(results_xgb, 'E:/项目/01 AGB-刘金莲/12 论文返修/结果/XGBoost_results_AGB-20-Ridge-new.xlsx') 
write_xlsx(results_catboost, 'E:/项目/01 AGB-刘金莲/12 论文返修/结果/CatBoost_results_AGB-20-Ridge-new.xlsx') 
write_xlsx(results_svm, 'E:/项目/01 AGB-刘金莲/12 论文返修/结果/SVM_results_AGB-20-Ridge-new.xlsx')
write_xlsx(results_ridge, 'E:/项目/01 AGB-刘金莲/12 论文返修/结果/Ridge_results_AGB-20-Ridge-new.xlsx')  # KNN改为Ridge
write_xlsx(test_results, 'E:/项目/01 AGB-刘金莲/12 论文返修/结果/test_validation_results_AGB-20-Ridge-new.xlsx')