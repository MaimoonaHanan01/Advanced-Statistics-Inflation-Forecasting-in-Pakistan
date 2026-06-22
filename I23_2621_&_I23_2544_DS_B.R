# ------------------ Load Required Libraries ------------------
library(tidyverse)
library(ggcorrplot)
library(reshape2)
library(readr)
library(ggplot2)
library(tseries)
library(forecast)
library(caret)
library(glmnet)
library(e1071)
library(randomForest)
library(Metrics)


# Get the current working directory to save outputs
current_dir <- getwd()

# ------------------ Read and Clean Dataset ------------------
# Read the dataset
data <- read.csv("InflationDataset.csv")  # Replace with actual file path


# Convert all columns to numeric
data <- data %>%
  mutate(across(everything(), ~as.numeric(as.character(.))))

# Check for missing values
missing_summary <- sapply(data, function(x) sum(is.na(x)))
print(missing_summary)

# Handle missing values (imputation using column mean)
data <- data %>%
  mutate(across(everything(), ~ifelse(is.na(.), mean(., na.rm = TRUE), .)))

# Clean data by removing the Time/Year column
data_clean <- data %>%
  select(-Time)  # Use the correct column name based on your dataset
data_clean


# Define a function to calculate the mode of a given variable
getmode <- function(v) {
  # `unique()` returns the unique values in the vector
  uniqv <- unique(v)
  # `tabulate()` counts the occurrences of each unique value, and `which.max()` finds the most frequent one
  uniqv[which.max(tabulate(match(v, uniqv)))]
}

# Apply the mode function to each numeric variable in the dataset
# `sapply()` applies a function to each column in the dataset
# Here, we only apply `getmode` to numeric columns identified by `is.numeric`
modes <- sapply(data_clean[, sapply(data_clean, is.numeric)], getmode)

# Print the summary statistics
cat("Summary Statistics for Numeric Variables:\n")
print(summary(data))

# Print the mode of each numeric variable
cat("\nMode of Each Variable:\n")
print(modes)

# ------------------ Correlation Analysis ------------------

# Task-03: Box and Whisker Plots for all numeric variables
# Extract only the numeric data from the dataset for plotting
numeric_data <- data_clean %>% select_if(is.numeric)

# Reshape data to long format for creating box plots
# `melt()` converts wide data into long format, where each numeric value is paired with its variable name
melted_data <- melt(numeric_data)

# Create a box plot to visualize the distribution of numeric variables
boxplot_plot <- ggplot(melted_data, aes(x = variable, y = value, fill = variable)) + 
  geom_boxplot() +
  theme_minimal() + 
  labs(
    title = "Box and Whisker Plots for All Variables", 
    x = "Variables", 
    y = "Values"
  ) + 
  # `scale_fill_brewer()` assigns colors to each variable using a predefined palette
  scale_fill_brewer(palette = "Set3") +
  # Adjust x-axis text for better readability
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

print(boxplot_plot)

# Save the box plot to the current working directory
ggsave(file.path(current_dir, "boxplot.png"), plot = boxplot_plot, width = 10, height = 6)

# Create the scatter plot matrix directly
pairs(data_clean, 
      main = "Scatter Plot Grid for All Variables", 
      pch = 21,  
      col = rainbow(ncol(data_clean)))  # Assuming data_clean is all numeric

# Save the scatter plot matrix as an image
png(filename = file.path(current_dir, "scatter_plot.png"), width = 800, height = 800)
pairs(data_clean, 
      main = "Scatter Plot Grid for All Variables", 
      pch = 21,  
      col = rainbow(ncol(data_clean)))
dev.off()
# Recalculate correlation matrix without Time/Year
cor_matrix <- cor(data_cleaned, use = "complete.obs")

# Select top 10 variables most correlated with CPI
cpi_corr <- sort(abs(cor_matrix["CPI",]), decreasing = TRUE)
top10_vars <- names(cpi_corr)[2:11]  # Exclude CPI itself
top_10_vars
cpi_corr

# Create long-format data for plotting
data_long <- data_cleaned %>%
  select(CPI, all_of(top10_vars)) %>%
  pivot_longer(cols = all_of(top10_vars), names_to = "Variable", values_to = "Value")

# Scatter plot grid for visualization
scater = ggplot(data_long, aes(x = Value, y = CPI)) +
  geom_point(color = "steelblue", alpha = 0.6) +
  geom_smooth(method = "lm", se = FALSE, color = "darkred") +
  facet_wrap(~Variable, scales = "free_x", ncol = 3) +
  labs(title = "Scatter Plot Grid: CPI vs Top 10 Correlated Variables",
       x = "Independent Variable Value",
       y = "CPI (Inflation)") +
  theme_minimal()
ggsave(file.path(current_dir, "ScatterPlot.png"), plot = scater, width = 10, height = 6)
# ------------------ Time Series Analysis ------------------
# Ensure data ends at 2023 and extend to 2024 with NA
years <- 1980:2024
ts_data <- ts(data$CPI, start = c(1980), frequency = 1)
ts_data

summary(ts_data)
autoplot(ts_data)
adf.test(ts_data)

# First differencing
ts_data_d1 = diff(ts_data, differences = 1)
autoplot(ts_data_d1)
adf.test(ts_data_d1)

# Second differencing
ts_data_d2 = diff(ts_data, differences = 2)
a=autoplot(ts_data_d2)
adf.test(ts_data_d2)
ggsave(file.path(current_dir, "Time Series Stationary.png"), plot = a, width = 10, height = 6)

# Plot PACF and ACF
Pacf(ts_data_d2, plot = TRUE, main = "PACF Plot")
Acf(ts_data_d2, plot = TRUE, main = "ACF Plot")

# ------------------ Split Data for Training and Testing ------------------
# Split data into train and test (ensure consistency across models)
train_size <- floor(0.8 * length(ts_data))
train <- window(ts_data, start = c(1980), end = c(2020))  # Training from 1980 to 2020
test <- window(ts_data, start = c(2021), end = c(2024))  # Testing from 2021 to 2024

# ------------------ ARIMA Model ------------------
# Fit ARIMA model
model <- Arima(train, order = c(2, 2, 1))  # Or use auto.arima(train)
summary(model)

# Forecast ARIMA model
forecasted <- forecast(model, h = length(test))


# ----- Plot Forecast -----
autoplot(train, series = "Train") +
  autolayer(test, series = "Test") +
  autolayer(forecasted$mean, series = "Forecast", PI = FALSE) +
  ggtitle("Inflation Forecast with ARIMA") +
  xlab("Year") + ylab("CPI / Inflation") +
  scale_color_manual(values = c("Train" = "black", "Test" = "green", "Forecast" = "orange")) +
  theme_minimal()

# ------------------ Machine Learning Models ------------------
# Prepare data for ML models
ml_data <- data %>%
  mutate(Year = data$Time) %>%
  select(Year, CPI, all_of(top10_vars))

# Ensure consistent train-test split
set.seed(123)  # Ensuring reproducibility
train_data <- ml_data %>% filter(Year <= 2020)
test_data <- ml_data %>% filter(Year >= 2021)
x_train <- as.matrix(train_data %>% select(-CPI, -Year))
y_train <- train_data$CPI

x_test <- as.matrix(test_data %>% select(-CPI, -Year))
y_test <- test_data$CPI
# Standardize the predictors
preProc <- preProcess(x_train, method = c("center", "scale"))
x_train_scaled <- predict(preProc, x_train)
x_test_scaled <- predict(preProc, x_test)

# ------------------ LASSO ------------------
lasso_model <- cv.glmnet(x_train_scaled, y_train, alpha = 1)
lasso_pred <- predict(lasso_model, s = lasso_model$lambda.min, newx = x_test_scaled)

# ------------------ RIDGE ------------------
ridge_model <- cv.glmnet(x_train_scaled, y_train, alpha = 0)
ridge_pred <- predict(ridge_model, s = ridge_model$lambda.min, newx = x_test_scaled)

# ------------------ ELASTIC NET ------------------
elastic_model <- cv.glmnet(x_train_scaled, y_train, alpha = 0.5)
elastic_pred <- predict(elastic_model, s = elastic_model$lambda.min, newx = x_test_scaled)

# ------------------ SVR ------------------
svr_model <- svm(CPI ~ ., data = train_data, kernel = "radial", scale = TRUE)
svr_pred <- predict(svr_model, newdata = test_data)

# ------------------ RANDOM FOREST ------------------
rf_model <- randomForest(CPI ~ ., data = train_data, ntree = 100)
rf_pred <- predict(rf_model, newdata = test_data)

# ------------------ Model Evaluation ------------------
# Comparison function
evaluate_model <- function(true, pred) {
  data.frame(
    RMSE = rmse(true, pred),
    MAE = mae(true, pred),
    R2 = R2_Score(pred, true)
  )
}

# R2 custom function
R2_Score <- function(pred, actual) {
  cor(pred, actual)^2
}

# Evaluate all models
results <- rbind(
  Lasso = evaluate_model(y_test, lasso_pred),
  Ridge = evaluate_model(y_test, ridge_pred),
  ElasticNet = evaluate_model(y_test, elastic_pred),
  SVR = evaluate_model(y_test, svr_pred),
  RandomForest = evaluate_model(y_test, rf_pred)
)

print("📊 Model Performance Comparison:")
print(round(results, 4))

# ------------------ Plot Model Predictions ------------------
# Add year column back
year_col <- 1980:2020
test_years <- 2021:2024

# Construct data frame for plotting
plot_df <- data.frame(
  Year = test_years,
  Actual = test,
  ARIMA = as.numeric(forecasted$mean),
  Lasso = as.numeric(lasso_pred),
  Ridge = as.numeric(ridge_pred),
  ElasticNet = as.numeric(elastic_pred),
  SVR = as.numeric(svr_pred),
  RandomForest = as.numeric(rf_pred)
)

# Convert to long format
plot_long <- melt(plot_df, id.vars = "Year", variable.name = "Model", value.name = "CPI")

# Plot
ggplot(plot_long, aes(x = Year, y = CPI, color = Model)) +
  geom_line(size = 1) +
  geom_point(alpha = 0.5) +
  labs(title = "📈 CPI Forecasts: Actual vs Model Predictions",
       x = "Year",
       y = "CPI Value",
       color = "Model") +
  theme_minimal() +
  theme(legend.position = "bottom")
plot_df
# ------------------ Model Error Analysis ------------------
# Calculate MSE for each model
mse_arima <- mse(y_test, as.numeric(forecasted$mean))
mse_lasso <- mse(y_test, as.numeric(lasso_pred))
mse_ridge <- mse(y_test, as.numeric(ridge_pred))
mse_elastic <- mse(y_test, as.numeric(elastic_pred))
mse_svr <- mse(y_test, as.numeric(svr_pred))
mse_rf <- mse(y_test, as.numeric(rf_pred))

# Display MSEs
mse_values <- data.frame(
  Model = c("ARIMA", "Lasso", "Ridge", "Elastic Net", "SVR", "Random Forest"),
  MSE = c(mse_arima, mse_lasso, mse_ridge, mse_elastic, mse_svr, mse_rf)
)

print(mse_values)



