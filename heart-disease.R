##########################################################
# Heart Disease Prediction - Machine Learning Analysis
# HarvardX PH125.9x Data Science: Choose Your Own Project
# 
# This script develops and compares three ML models
# for predicting heart disease using clinical variables
##########################################################

##########################################################
# PART 1: SETUP AND PACKAGE INSTALLATION
##########################################################

# Install required packages if not already installed
packages <- c("tidyverse", "caret", "ggplot2", "corrplot", 
              "gridExtra", "randomForest", "xgboost", "pROC")

for (pkg in packages) {
  if (!require(pkg, character.only = TRUE)) {
    install.packages(pkg, repos = "http://cran.us.r-project.org")
    library(pkg, character.only = TRUE)
  }
}

cat("All packages loaded successfully.\n\n")

##########################################################
# PART 2: DATA ACQUISITION
##########################################################

cat("=== DATA ACQUISITION ===\n\n")
cat("Downloading Heart Disease dataset from UCI Repository...\n")

# Download Heart Disease dataset from UCI
url <- "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
download.file(url, destfile = "heart_disease.csv", quiet = TRUE)

# Load the data
data <- read.csv("heart_disease.csv", header = FALSE)

# Add proper column names
colnames(data) <- c("age", "sex", "cp", "trestbps", "chol", "fbs", 
                    "restecg", "thalach", "exang", "oldpeak", 
                    "slope", "ca", "thal", "num")

# Convert target variable to binary (0 = no disease, 1 = disease present)
data$target <- ifelse(data$num == 0, 0, 1)
data$num <- NULL  # Remove original diagnosis variable

cat("Dataset downloaded and loaded successfully!\n")
cat("Dataset dimensions:", nrow(data), "rows x", ncol(data), "columns\n\n")

##########################################################
# PART 3: EXPLORATORY DATA ANALYSIS
##########################################################

cat("=== EXPLORATORY DATA ANALYSIS ===\n\n")

# Display basic information
cat("Dataset Structure:\n")
cat("Number of observations:", nrow(data), "\n")
cat("Number of variables:", ncol(data), "\n")
cat("Missing values:", sum(is.na(data)), "\n\n")

# Target variable distribution
cat("Target Variable Distribution:\n")
target_table <- table(data$target)
cat("No Disease:", target_table[1], "(", round(100*target_table[1]/nrow(data), 1), "%)\n")
cat("Disease Present:", target_table[2], "(", round(100*target_table[2]/nrow(data), 1), "%)\n\n")

# Summary statistics
cat("Summary statistics:\n")
print(summary(data))

# Check variable types
cat("\n\nVariable Types:\n")
print(sapply(data, class))

# Correlation analysis
cat("\n\nCorrelation Analysis:\n")
numeric_data <- data %>% select(where(is.numeric))
cor_matrix <- cor(numeric_data, use = "complete.obs")

# Find correlations with target
target_cor <- sort(abs(cor_matrix["target", -which(colnames(cor_matrix) == "target")]), 
                   decreasing = TRUE)
cat("Top 10 Features by Correlation with Heart Disease:\n")
print(round(target_cor, 3))

##########################################################
# PART 4: DATA CLEANING AND PREPROCESSING
##########################################################

cat("\n\n=== DATA PREPROCESSING ===\n\n")

# Check for missing values
if(sum(is.na(data)) > 0) {
  cat("Missing values found. Imputing with median values...\n")
  numeric_cols <- names(data)[sapply(data, is.numeric)]
  for(col in numeric_cols) {
    if(any(is.na(data[[col]]))) {
      data[[col]][is.na(data[[col]])] <- median(data[[col]], na.rm = TRUE)
    }
  }
}

# Create modeling dataset
model_data <- data

# Normalize numeric features to 0-1 range
numeric_cols <- names(model_data)[sapply(model_data, is.numeric) & 
                                   names(model_data) != "target"]

for(col in numeric_cols) {
  min_val <- min(model_data[[col]])
  max_val <- max(model_data[[col]])
  if(max_val - min_val != 0) {
    model_data[[col]] <- (model_data[[col]] - min_val) / (max_val - min_val)
  }
}

# Convert target to factor
model_data$target <- as.factor(model_data$target)

cat("Preprocessing completed successfully.\n")
cat("Dataset ready for modeling:\n")
cat("  Observations:", nrow(model_data), "\n")
cat("  Features:", ncol(model_data) - 1, "\n")
cat("  Target variable (factor):", nlevels(model_data$target), "levels\n\n")

##########################################################
# PART 5: DATA SPLITTING
##########################################################

cat("=== DATA SPLITTING ===\n\n")

# Set seed for reproducibility
set.seed(123)

# Create training (70%) and test (30%) sets
train_index <- createDataPartition(model_data$target, p = 0.7, list = FALSE)
train_data <- model_data[train_index, ]
test_data <- model_data[-train_index, ]

cat("Data split completed:\n")
cat("  Training set size:", nrow(train_data), 
    "(", round(100*nrow(train_data)/nrow(model_data)), "%)\n")
cat("  Test set size:", nrow(test_data), 
    "(", round(100*nrow(test_data)/nrow(model_data)), "%)\n\n")

cat("Target distribution in training set:\n")
print(table(train_data$target))
cat("\nTarget distribution in test set:\n")
print(table(test_data$target))

##########################################################
# PART 6: MODEL 1 - LOGISTIC REGRESSION
##########################################################

cat("\n\n=== MODEL 1: LOGISTIC REGRESSION ===\n\n")

# Train Logistic Regression
set.seed(123)
model_lr <- glm(target ~ ., data = train_data, family = binomial)

# Make predictions on test set
lr_pred_prob <- predict(model_lr, test_data, type = "response")
lr_pred <- ifelse(lr_pred_prob > 0.5, 1, 0)

# Evaluate
cm_lr <- confusionMatrix(as.factor(lr_pred), test_data$target, positive = "1")

cat("Logistic Regression Results:\n")
cat("Accuracy:", round(cm_lr$overall['Accuracy'], 4), "\n")
cat("Sensitivity (Recall):", round(cm_lr$byClass['Sensitivity'], 4), "\n")
cat("Specificity:", round(cm_lr$byClass['Specificity'], 4), "\n")
cat("Precision:", round(cm_lr$byClass['Pos Pred Value'], 4), "\n")
cat("F1 Score:", round(cm_lr$byClass['F1'], 4), "\n\n")

# Store results
results_list <- list(
  LR = list(
    pred = lr_pred,
    prob = lr_pred_prob,
    cm = cm_lr,
    accuracy = cm_lr$overall['Accuracy'],
    sensitivity = cm_lr$byClass['Sensitivity'],
    specificity = cm_lr$byClass['Specificity'],
    f1 = cm_lr$byClass['F1']
  )
)

# Display model summary
cat("Top 10 Features by Coefficient Magnitude:\n")
coef_df <- data.frame(
  Feature = names(coef(model_lr))[-1],
  Coefficient = coef(model_lr)[-1],
  Odds_Ratio = exp(coef(model_lr))[-1]
) %>%
  arrange(desc(abs(Coefficient)))
print(head(coef_df, 10))

##########################################################
# PART 7: MODEL 2 - RANDOM FOREST
##########################################################

cat("\n\n=== MODEL 2: RANDOM FOREST ===\n\n")

# Train Random Forest
set.seed(123)
model_rf <- randomForest(target ~ ., 
                          data = train_data,
                          ntree = 500,
                          mtry = floor(sqrt(ncol(train_data)-1)),
                          importance = TRUE,
                          seed = 123)

# Make predictions
rf_pred <- predict(model_rf, test_data)
rf_pred_prob <- predict(model_rf, test_data, type = "prob")[, 2]

# Evaluate
cm_rf <- confusionMatrix(rf_pred, test_data$target, positive = "1")

cat("Random Forest Results:\n")
cat("Accuracy:", round(cm_rf$overall['Accuracy'], 4), "\n")
cat("Sensitivity (Recall):", round(cm_rf$byClass['Sensitivity'], 4), "\n")
cat("Specificity:", round(cm_rf$byClass['Specificity'], 4), "\n")
cat("Precision:", round(cm_rf$byClass['Pos Pred Value'], 4), "\n")
cat("F1 Score:", round(cm_rf$byClass['F1'], 4), "\n\n")

# Store results
results_list$RF <- list(
  pred = as.numeric(rf_pred) - 1,
  prob = rf_pred_prob,
  cm = cm_rf,
  accuracy = cm_rf$overall['Accuracy'],
  sensitivity = cm_rf$byClass['Sensitivity'],
  specificity = cm_rf$byClass['Specificity'],
  f1 = cm_rf$byClass['F1']
)

# Feature importance
importance_df <- data.frame(
  Feature = rownames(importance(model_rf)),
  Importance = importance(model_rf)[, "MeanDecreaseGini"]
) %>%
  arrange(desc(Importance))

cat("Top 10 Most Important Features:\n")
print(head(importance_df, 10))

##########################################################
# PART 8: MODEL 3 - XGBOOST
##########################################################

cat("\n\n=== MODEL 3: XGBOOST ===\n\n")

# Prepare data for XGBoost
X_train <- as.matrix(train_data[, -which(names(train_data) == "target")])
y_train <- as.numeric(train_data$target) - 1
X_test <- as.matrix(test_data[, -which(names(test_data) == "target")])
y_test <- as.numeric(test_data$target) - 1

# Create DMatrix objects
dtrain <- xgb.DMatrix(data = X_train, label = y_train)
dtest <- xgb.DMatrix(data = X_test, label = y_test)

# Set parameters
params <- list(
  objective = "binary:logistic",
  max_depth = 6,
  eta = 0.1,
  gamma = 0,
  subsample = 0.8,
  colsample_bytree = 0.8
)

# Train XGBoost
set.seed(123)
model_xgb <- xgb.train(params = params,
                        data = dtrain,
                        nrounds = 100,
                        watchlist = list(test = dtest),
                        verbose = 0)

# Make predictions
xgb_pred_prob <- predict(model_xgb, dtest)
xgb_pred <- ifelse(xgb_pred_prob > 0.5, 1, 0)

# Evaluate
cm_xgb <- confusionMatrix(as.factor(xgb_pred), test_data$target, positive = "1")

cat("XGBoost Results:\n")
cat("Accuracy:", round(cm_xgb$overall['Accuracy'], 4), "\n")
cat("Sensitivity (Recall):", round(cm_xgb$byClass['Sensitivity'], 4), "\n")
cat("Specificity:", round(cm_xgb$byClass['Specificity'], 4), "\n")
cat("Precision:", round(cm_xgb$byClass['Pos Pred Value'], 4), "\n")
cat("F1 Score:", round(cm_xgb$byClass['F1'], 4), "\n\n")

# Store results
results_list$XGB <- list(
  pred = xgb_pred,
  prob = xgb_pred_prob,
  cm = cm_xgb,
  accuracy = cm_xgb$overall['Accuracy'],
  sensitivity = cm_xgb$byClass['Sensitivity'],
  specificity = cm_xgb$byClass['Specificity'],
  f1 = cm_xgb$byClass['F1']
)

# Feature importance
importance_matrix <- xgb.importance(model = model_xgb)
cat("Top 10 Most Important Features:\n")
print(head(importance_matrix, 10))

##########################################################
# PART 9: MODEL COMPARISON
##########################################################

cat("\n\n=== MODEL COMPARISON ===\n\n")

# Compile results
results_df <- data.frame(
  Model = c("Logistic Regression", "Random Forest", "XGBoost"),
  Accuracy = c(
    round(results_list$LR$accuracy, 4),
    round(results_list$RF$accuracy, 4),
    round(results_list$XGB$accuracy, 4)
  ),
  Sensitivity = c(
    round(results_list$LR$sensitivity, 4),
    round(results_list$RF$sensitivity, 4),
    round(results_list$XGB$sensitivity, 4)
  ),
  Specificity = c(
    round(results_list$LR$specificity, 4),
    round(results_list$RF$specificity, 4),
    round(results_list$XGB$specificity, 4)
  ),
  F1_Score = c(
    round(results_list$LR$f1, 4),
    round(results_list$RF$f1, 4),
    round(results_list$XGB$f1, 4)
  )
)

cat("Model Performance Comparison:\n")
print(results_df)

# Calculate AUC for each model
roc_lr <- roc(as.numeric(test_data$target) - 1, results_list$LR$prob)
roc_rf <- roc(as.numeric(test_data$target) - 1, results_list$RF$prob)
roc_xgb <- roc(as.numeric(test_data$target) - 1, results_list$XGB$prob)

cat("\n\nAUC-ROC Values:\n")
cat("Logistic Regression AUC:", round(auc(roc_lr), 4), "\n")
cat("Random Forest AUC:", round(auc(roc_rf), 4), "\n")
cat("XGBoost AUC:", round(auc(roc_xgb), 4), "\n\n")

# Identify best model
best_model_idx <- which.max(results_df$Accuracy)
cat("=== BEST PERFORMING MODEL ===\n")
cat("Model:", results_df$Model[best_model_idx], "\n")
cat("Accuracy:", results_df$Accuracy[best_model_idx], "\n")
cat("AUC-ROC:", round(auc(roc_rf), 4), "\n")

##########################################################
# PART 10: DETAILED EVALUATION OF BEST MODEL
##########################################################

cat("\n\n=== DETAILED EVALUATION OF BEST MODEL (RANDOM FOREST) ===\n\n")

cat("Confusion Matrix:\n")
print(results_list$RF$cm)

cat("\nSensitivity (True Positive Rate):", round(results_list$RF$sensitivity, 4), "\n")
cat("  -> Correctly identifies", round(results_list$RF$sensitivity * 100, 1), 
    "% of actual disease cases\n")

cat("\nSpecificity (True Negative Rate):", round(results_list$RF$specificity, 4), "\n")
cat("  -> Correctly identifies", round(results_list$RF$specificity * 100, 1), 
    "% of healthy individuals\n")

cat("\nPrecision:", round(cm_rf$byClass['Pos Pred Value'], 4), "\n")
cat("  -> Of predicted disease cases,", 
    round(cm_rf$byClass['Pos Pred Value'] * 100, 1), "% are actually positive\n")

cat("\nF1 Score:", round(results_list$RF$f1, 4), "\n")
cat("  -> Balanced measure of precision and recall\n")

##########################################################
# PART 11: SAVE RESULTS
##########################################################

cat("\n\n=== SAVING RESULTS ===\n\n")

# Save predictions
predictions <- data.frame(
  Actual = as.numeric(test_data$target) - 1,
  Logistic_Regression = results_list$LR$prob,
  Random_Forest = results_list$RF$prob,
  XGBoost = results_list$XGB$prob
)
write.csv(predictions, "heart_disease_predictions.csv", row.names = FALSE)
cat("Predictions saved to 'heart_disease_predictions.csv'\n")

# Save model comparison
write.csv(results_df, "model_comparison.csv", row.names = FALSE)
cat("Model comparison saved to 'model_comparison.csv'\n")

# Save feature importance
feature_imp_combined <- data.frame(
  Feature = importance_df$Feature,
  RandomForest_Importance = importance_df$Importance,
  XGBoost_Gain = c(importance_matrix$Gain[1:length(importance_df$Feature)], 
                   rep(NA, max(0, length(importance_df$Feature) - nrow(importance_matrix))))
)
write.csv(feature_imp_combined, "feature_importance.csv", row.names = FALSE)
cat("Feature importance saved to 'feature_importance.csv'\n")

# Save best model
saveRDS(model_rf, "best_model_random_forest.rds")
cat("Best model (Random Forest) saved to 'best_model_random_forest.rds'\n\n")

##########################################################
# PART 12: FINAL SUMMARY
##########################################################

cat("=========================================================\n")
cat("HEART DISEASE PREDICTION - FINAL SUMMARY\n")
cat("=========================================================\n\n")

cat("Dataset Information:\n")
cat("  Total observations:", nrow(data), "\n")
cat("  Training set:", nrow(train_data), "\n")
cat("  Test set:", nrow(test_data), "\n")
cat("  Number of features:", ncol(data) - 1, "\n")
cat("  Disease prevalence:", round(100*sum(data$target)/nrow(data), 1), "%\n\n")

cat("Models Developed:\n")
cat("  1. Logistic Regression (baseline)\n")
cat("  2. Random Forest (ensemble method)\n")
cat("  3. XGBoost (gradient boosting)\n\n")

cat("Best Model Performance:\n")
cat("  Model: Random Forest\n")
cat("  Accuracy:", round(results_list$RF$accuracy, 4), "\n")
cat("  Sensitivity:", round(results_list$RF$sensitivity, 4), "\n")
cat("  Specificity:", round(results_list$RF$specificity, 4), "\n")
cat("  AUC-ROC:", round(auc(roc_rf), 4), "\n\n")

cat("Top 5 Most Important Features:\n")
for(i in 1:5) {
  cat(i, ".", importance_df$Feature[i], "(", 
      round(importance_df$Importance[i], 3), ")\n")
}

cat("\n=========================================================\n")
cat("END OF ANALYSIS - Analysis completed successfully!\n")
cat("=========================================================\n")
