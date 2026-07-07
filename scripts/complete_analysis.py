import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
import os
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

print("="*60)
print("TASK 1: DATA CLEANING, EDA, AND STATIONARITY TESTING")
print("="*60)

# Load raw data
tickers = ['TSLA', 'BND', 'SPY']
data_dict = {}
for ticker in tickers:
    data_dict[ticker] = pd.read_csv(r'c:\Users\hp\Desktop\weather app\data\raw\{}_raw.csv'.format(ticker), index_col='Date', parse_dates=True)
    print(f"\n{ticker} loaded: {data_dict[ticker].shape}")
    print(f"Columns: {list(data_dict[ticker].columns)}")

# Data cleaning
print("\n" + "="*60)
print("DATA CLEANING")
print("="*60)

for ticker in tickers:
    # Check missing values
    missing = data_dict[ticker].isnull().sum()
    print(f"\n{ticker} - Missing values before cleaning:")
    print(missing)
    
    # Handle missing values
    data_dict[ticker] = data_dict[ticker].ffill().bfill()
    print(f"{ticker} - Missing values after cleaning: {data_dict[ticker].isnull().sum().sum()}")

# Calculate daily returns
print("\n" + "="*60)
print("CALCULATING DAILY RETURNS")
print("="*60)

returns_dict = {}
for ticker in tickers:
    returns_dict[ticker] = data_dict[ticker]['Close'].pct_change().dropna()
    print(f"{ticker}: Daily returns calculated ({len(returns_dict[ticker])} observations)")

# Create combined returns DataFrame
returns_df = pd.DataFrame()
for ticker in tickers:
    returns_df[ticker] = returns_dict[ticker]

# EDA Visualizations
print("\n" + "="*60)
print("GENERATING EDA VISUALIZATIONS")
print("="*60)

os.makedirs(r'c:\Users\hp\Desktop\weather app\data\processed', exist_ok=True)

# Visualization 1: Closing Prices
fig, axes = plt.subplots(3, 1, figsize=(14, 12))
for idx, ticker in enumerate(tickers):
    ax = axes[idx]
    ax.plot(data_dict[ticker].index, data_dict[ticker]['Close'], linewidth=1.5)
    ax.set_title(f'{ticker} - Closing Price (2015-2026)', fontsize=12, fontweight='bold')
    ax.set_xlabel('Date', fontsize=10)
    ax.set_ylabel('Price ($)', fontsize=10)
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(r'c:\Users\hp\Desktop\weather app\data\processed\closing_prices.png', dpi=300, bbox_inches='tight')
print("✓ Saved: closing_prices.png")

# Visualization 2: Daily Returns
fig, axes = plt.subplots(3, 1, figsize=(14, 12))
for idx, ticker in enumerate(tickers):
    ax = axes[idx]
    ax.plot(returns_dict[ticker].index, returns_dict[ticker], linewidth=0.8, alpha=0.7)
    ax.set_title(f'{ticker} - Daily Returns', fontsize=12, fontweight='bold')
    ax.set_xlabel('Date', fontsize=10)
    ax.set_ylabel('Daily Return', fontsize=10)
    ax.axhline(y=0, color='red', linestyle='--', alpha=0.5)
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(r'c:\Users\hp\Desktop\weather app\data\processed\daily_returns.png', dpi=300, bbox_inches='tight')
print("✓ Saved: daily_returns.png")

# Visualization 3: Rolling Volatility
fig, axes = plt.subplots(3, 1, figsize=(14, 12))
for idx, ticker in enumerate(tickers):
    ax = axes[idx]
    rolling_std = returns_dict[ticker].rolling(window=30).std()
    ax.plot(rolling_std.index, rolling_std, linewidth=1.5, color='orange')
    ax.set_title(f'{ticker} - 30-Day Rolling Volatility', fontsize=12, fontweight='bold')
    ax.set_xlabel('Date', fontsize=10)
    ax.set_ylabel('Volatility (Std Dev)', fontsize=10)
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(r'c:\Users\hp\Desktop\weather app\data\processed\rolling_volatility.png', dpi=300, bbox_inches='tight')
print("✓ Saved: rolling_volatility.png")

# Visualization 4: Returns Distribution
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for idx, ticker in enumerate(tickers):
    ax = axes[idx]
    ax.hist(returns_dict[ticker], bins=50, edgecolor='black', alpha=0.7)
    ax.set_title(f'{ticker} - Returns Distribution', fontsize=11, fontweight='bold')
    ax.set_xlabel('Daily Return', fontsize=9)
    ax.set_ylabel('Frequency', fontsize=9)
    ax.axvline(x=returns_dict[ticker].mean(), color='red', linestyle='--', 
               label=f'Mean: {returns_dict[ticker].mean():.4f}')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(r'c:\Users\hp\Desktop\weather app\data\processed\returns_distribution.png', dpi=300, bbox_inches='tight')
print("✓ Saved: returns_distribution.png")

# Visualization 5: Correlation Heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(returns_df.corr(), annot=True, cmap='coolwarm', center=0, 
            square=True, linewidths=1, cbar_kws={"shrink": 0.8})
plt.title('Correlation Matrix - Daily Returns', fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig(r'c:\Users\hp\Desktop\weather app\data\processed\correlation_heatmap.png', dpi=300, bbox_inches='tight')
print("✓ Saved: correlation_heatmap.png")

# Stationarity Testing
print("\n" + "="*60)
print("STATIONARITY TESTING (ADF TEST)")
print("="*60)

from statsmodels.tsa.stattools import adfuller

def perform_adf_test(series, title):
    result = adfuller(series.dropna())
    print(f"\n{title}")
    print(f"  ADF Statistic: {result[0]:.4f}")
    print(f"  p-value: {result[1]:.4f}")
    if result[1] < 0.05:
        print(f"  Result: STATIONARY (reject H0)")
    else:
        print(f"  Result: NON-STATIONARY (fail to reject H0)")
    return result

# Test on closing prices
for ticker in tickers:
    perform_adf_test(data_dict[ticker]['Close'], f"{ticker} - Closing Prices")

# Test on daily returns
for ticker in tickers:
    perform_adf_test(returns_dict[ticker], f"{ticker} - Daily Returns")

# Risk Metrics
print("\n" + "="*60)
print("RISK METRICS")
print("="*60)

# Value at Risk (95%)
print("\nValue at Risk (VaR) - 95% Confidence:")
for ticker in tickers:
    var_95 = np.percentile(returns_dict[ticker], 5)
    print(f"  {ticker}: {var_95:.4f} ({var_95*100:.2f}%)")

# Sharpe Ratio
risk_free_rate = 0.02
trading_days = 252

print("\nSharpe Ratio (Annualized):")
for ticker in tickers:
    annual_return = returns_dict[ticker].mean() * trading_days
    annual_vol = returns_dict[ticker].std() * np.sqrt(trading_days)
    sharpe_ratio = (annual_return - risk_free_rate) / annual_vol
    print(f"  {ticker}:")
    print(f"    Annual Return: {annual_return:.4f} ({annual_return*100:.2f}%)")
    print(f"    Annual Volatility: {annual_vol:.4f} ({annual_vol*100:.2f}%)")
    print(f"    Sharpe Ratio: {sharpe_ratio:.4f}")

# Save processed data
print("\n" + "="*60)
print("SAVING PROCESSED DATA")
print("="*60)

for ticker in tickers:
    data_dict[ticker].to_csv(r'c:\Users\hp\Desktop\weather app\data\processed\{}_processed.csv'.format(ticker))
    returns_dict[ticker].to_csv(r'c:\Users\hp\Desktop\weather app\data\processed\{}_returns.csv'.format(ticker))
    print(f"✓ Saved: {ticker}_processed.csv")
    print(f"✓ Saved: {ticker}_returns.csv")

returns_df.to_csv(r'c:\Users\hp\Desktop\weather app\data\processed\combined_returns.csv')
print("✓ Saved: combined_returns.csv")

print("\n" + "="*60)
print("TASK 1 COMPLETE!")
print("="*60)

print("\n" + "="*60)
print("TASK 2: FORECASTING MODELS")
print("="*60)

# Prepare TSLA data for forecasting
tsla_close = data_dict['TSLA']['Close'].copy()
train_end = '2024-12-31'
train_data = tsla_close[tsla_close.index <= train_end]
test_data = tsla_close[tsla_close.index > train_end]

print(f"\nTraining data: {train_data.shape} ({train_data.index.min()} to {train_data.index.max()})")
print(f"Test data: {test_data.shape} ({test_data.index.min()} to {test_data.index.max()})")

# Visualize train-test split
plt.figure(figsize=(14, 6))
plt.plot(train_data.index, train_data, label='Training Data', color='blue', linewidth=1.5)
plt.plot(test_data.index, test_data, label='Test Data', color='red', linewidth=1.5)
plt.axvline(x=pd.to_datetime(train_end), color='black', linestyle='--', label='Split Point')
plt.title('TSLA Price - Train/Test Split', fontsize=14, fontweight='bold')
plt.xlabel('Date', fontsize=12)
plt.ylabel('Price ($)', fontsize=12)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(r'c:\Users\hp\Desktop\weather app\data\processed\train_test_split.png', dpi=300, bbox_inches='tight')
print("✓ Saved: train_test_split.png")

# SARIMA Model
print("\n" + "="*60)
print("SARIMA MODEL")
print("="*60)

from statsmodels.tsa.statespace.sarimax import SARIMAX
from pmdarima import auto_arima
from sklearn.metrics import mean_absolute_error, mean_squared_error

print("Running auto_arima to find optimal parameters...")
print("This may take several minutes...")

auto_model = auto_arima(
    train_data,
    start_p=0, start_q=0,
    max_p=3, max_q=3,
    start_P=0, start_Q=0,
    max_P=1, max_Q=1,
    m=5,
    seasonal=True,
    d=1,
    D=1,
    trace=True,
    error_action='ignore',
    suppress_warnings=True,
    stepwise=True,
    information_criterion='aic'
)

print(f"\nOptimal ARIMA order: {auto_model.order}")
print(f"Optimal seasonal order: {auto_model.seasonal_order}")

# Fit SARIMA model
print("\nFitting SARIMA model...")
sarima_model = SARIMAX(
    train_data,
    order=auto_model.order,
    seasonal_order=auto_model.seasonal_order,
    enforce_stationarity=False,
    enforce_invertibility=False
)

sarima_results = sarima_model.fit(disp=False)
print("SARIMA model fitted successfully")

# Generate forecasts
n_test = len(test_data)
sarima_forecast = sarima_results.get_forecast(steps=n_test)
sarima_pred = sarima_forecast.predicted_mean
sarima_conf_int = sarima_forecast.conf_int()

# Calculate metrics
sarima_mae = mean_absolute_error(test_data, sarima_pred)
sarima_rmse = np.sqrt(mean_squared_error(test_data, sarima_pred))
sarima_mape = np.mean(np.abs((test_data - sarima_pred) / test_data)) * 100

print(f"\nSARIMA Performance:")
print(f"  MAE: {sarima_mae:.4f}")
print(f"  RMSE: {sarima_rmse:.4f}")
print(f"  MAPE: {sarima_mape:.2f}%")

# Visualize SARIMA forecast
plt.figure(figsize=(14, 6))
plt.plot(train_data.index, train_data, label='Training Data', color='blue', alpha=0.7)
plt.plot(test_data.index, test_data, label='Actual Test Data', color='green', linewidth=2)
plt.plot(sarima_pred.index, sarima_pred, label='SARIMA Forecast', color='red', linewidth=2, linestyle='--')
plt.fill_between(
    sarima_conf_int.index,
    sarima_conf_int.iloc[:, 0],
    sarima_conf_int.iloc[:, 1],
    color='red', alpha=0.2, label='95% Confidence Interval'
)
plt.axvline(x=pd.to_datetime(train_end), color='black', linestyle=':', label='Train/Test Split')
plt.title('SARIMA Model - TSLA Price Forecast', fontsize=14, fontweight='bold')
plt.xlabel('Date', fontsize=12)
plt.ylabel('Price ($)', fontsize=12)
plt.legend(fontsize=10, loc='best')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(r'c:\Users\hp\Desktop\weather app\data\processed\sarima_forecast.png', dpi=300, bbox_inches='tight')
print("✓ Saved: sarima_forecast.png")

# LSTM Model
print("\n" + "="*60)
print("LSTM MODEL")
print("="*60)

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import MinMaxScaler

# Scale data
scaler = MinMaxScaler(feature_range=(0, 1))
train_scaled = scaler.fit_transform(train_data.values.reshape(-1, 1))
test_scaled = scaler.transform(test_data.values.reshape(-1, 1))

# Create sequences
def create_sequences(data, seq_length):
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i+seq_length])
        y.append(data[i+seq_length])
    return np.array(X), np.array(y)

seq_length = 60
X_train, y_train = create_sequences(train_scaled, seq_length)
X_test, y_test = create_sequences(test_scaled, seq_length)

print(f"Training sequences: X={X_train.shape}, y={y_train.shape}")
print(f"Test sequences: X={X_test.shape}, y={y_test.shape}")

# Build LSTM model
model = Sequential([
    LSTM(50, return_sequences=True, input_shape=(seq_length, 1)),
    Dropout(0.2),
    LSTM(50, return_sequences=False),
    Dropout(0.2),
    Dense(25),
    Dense(1)
])

model.compile(optimizer='adam', loss='mean_squared_error')
print("LSTM model architecture built")

# Train model
early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
print("Training LSTM model...")
history = model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=32,
    validation_split=0.1,
    callbacks=[early_stop],
    verbose=1
)

# Plot training history
plt.figure(figsize=(12, 5))
plt.plot(history.history['loss'], label='Training Loss', linewidth=2)
plt.plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
plt.title('LSTM Model Training History', fontsize=14, fontweight='bold')
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Loss (MSE)', fontsize=12)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(r'c:\Users\hp\Desktop\weather app\data\processed\lstm_training_history.png', dpi=300, bbox_inches='tight')
print("✓ Saved: lstm_training_history.png")

# Make predictions
lstm_test_pred = model.predict(X_test)
lstm_test_pred = scaler.inverse_transform(lstm_test_pred)
y_test_actual = scaler.inverse_transform(y_test)

# Align with dates
test_dates = test_data.index[seq_length:]
lstm_pred_series = pd.Series(lstm_test_pred.flatten(), index=test_dates)
lstm_actual_series = pd.Series(y_test_actual.flatten(), index=test_dates)

# Calculate metrics
lstm_mae = mean_absolute_error(lstm_actual_series, lstm_pred_series)
lstm_rmse = np.sqrt(mean_squared_error(lstm_actual_series, lstm_pred_series))
lstm_mape = np.mean(np.abs((lstm_actual_series - lstm_pred_series) / lstm_actual_series)) * 100

print(f"\nLSTM Performance:")
print(f"  MAE: {lstm_mae:.4f}")
print(f"  RMSE: {lstm_rmse:.4f}")
print(f"  MAPE: {lstm_mape:.2f}%")

# Visualize LSTM forecast
plt.figure(figsize=(14, 6))
plt.plot(train_data.index, train_data, label='Training Data', color='blue', alpha=0.7)
plt.plot(test_data.index, test_data, label='Actual Test Data', color='green', linewidth=2)
plt.plot(lstm_pred_series.index, lstm_pred_series, label='LSTM Forecast', color='orange', linewidth=2, linestyle='--')
plt.axvline(x=pd.to_datetime(train_end), color='black', linestyle=':', label='Train/Test Split')
plt.title('LSTM Model - TSLA Price Forecast', fontsize=14, fontweight='bold')
plt.xlabel('Date', fontsize=12)
plt.ylabel('Price ($)', fontsize=12)
plt.legend(fontsize=10, loc='best')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(r'c:\Users\hp\Desktop\weather app\data\processed\lstm_forecast.png', dpi=300, bbox_inches='tight')
print("✓ Saved: lstm_forecast.png")

# Model Comparison
print("\n" + "="*60)
print("MODEL COMPARISON")
print("="*60)

comparison_df = pd.DataFrame({
    'Model': ['SARIMA', 'LSTM'],
    'MAE': [sarima_mae, lstm_mae],
    'RMSE': [sarima_rmse, lstm_rmse],
    'MAPE (%)': [sarima_mape, lstm_mape]
})

print("\n" + comparison_df.to_string(index=False))

# Visual comparison
plt.figure(figsize=(14, 6))
plt.plot(test_data.index, test_data, label='Actual', color='green', linewidth=2.5)
plt.plot(sarima_pred.index, sarima_pred, label='SARIMA', color='red', linewidth=2, linestyle='--')
plt.plot(lstm_pred_series.index, lstm_pred_series, label='LSTM', color='orange', linewidth=2, linestyle='--')
plt.axvline(x=pd.to_datetime(train_end), color='black', linestyle=':', alpha=0.5)
plt.title('Model Comparison - SARIMA vs LSTM', fontsize=14, fontweight='bold')
plt.xlabel('Date', fontsize=12)
plt.ylabel('Price ($)', fontsize=12)
plt.legend(fontsize=11, loc='best')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(r'c:\Users\hp\Desktop\weather app\data\processed\model_comparison.png', dpi=300, bbox_inches='tight')
print("✓ Saved: model_comparison.png")

# Metrics comparison bar chart
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
metrics = ['MAE', 'RMSE', 'MAPE (%)']
colors = ['skyblue', 'lightcoral']

for idx, metric in enumerate(metrics):
    ax = axes[idx]
    bars = ax.bar(comparison_df['Model'], comparison_df[metric], color=colors, alpha=0.8, edgecolor='black')
    ax.set_title(metric, fontsize=12, fontweight='bold')
    ax.set_ylabel('Value', fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}', ha='center', va='bottom', fontsize=10)

plt.suptitle('Model Performance Metrics Comparison', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(r'c:\Users\hp\Desktop\weather app\data\processed\metrics_comparison.png', dpi=300, bbox_inches='tight')
print("✓ Saved: metrics_comparison.png")

# Save models
print("\n" + "="*60)
print("SAVING MODELS")
print("="*60)

import pickle
os.makedirs(r'c:\Users\hp\Desktop\weather app\models', exist_ok=True)

with open(r'c:\Users\hp\Desktop\weather app\models\sarima_model.pkl', 'wb') as f:
    pickle.dump(sarima_results, f)
print("✓ Saved: sarima_model.pkl")

model.save(r'c:\Users\hp\Desktop\weather app\models\lstm_model.h5')
print("✓ Saved: lstm_model.h5")

with open(r'c:\Users\hp\Desktop\weather app\models\scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print("✓ Saved: scaler.pkl")

comparison_df.to_csv(r'c:\Users\hp\Desktop\weather app\data\processed\model_comparison.csv', index=False)
print("✓ Saved: model_comparison.csv")

print("\n" + "="*60)
print("ALL TASKS COMPLETE!")
print("="*60)
print("\nGenerated files:")
print("  - Data visualizations in data/processed/")
print("  - Trained models in models/")
print("  - Model comparison results")
print("\nReady for interim submission!")
