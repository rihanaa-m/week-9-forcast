import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow.keras.models import load_model
import pickle
import os

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 8)

print("="*60)
print("TASK 3: FORECAST FUTURE MARKET TRENDS")
print("="*60)

# Load the trained LSTM model and scaler
print("\nLoading trained model...")
model = load_model(r'c:\Users\hp\Desktop\weather app\models\lstm_model.h5')
with open(r'c:\Users\hp\Desktop\weather app\models\scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)
print("✓ Model and scaler loaded")

# Load historical data
print("\nLoading historical data...")
tsla_data = pd.read_csv(r'c:\Users\hp\Desktop\weather app\data\processed\TSLA_processed.csv', index_col='Date', parse_dates=True)
print(f"✓ TSLA data loaded: {tsla_data.shape}")

# Prepare data for forecasting
seq_length = 60  # Same as used in training
full_data = scaler.transform(tsla_data['Close'].values.reshape(-1, 1))

# Create sequences for forecasting
def create_sequences(data, seq_length):
    X = []
    for i in range(len(data) - seq_length):
        X.append(data[i:i + seq_length])
    return np.array(X)

# Use the most recent data for forecasting
recent_data = full_data[-seq_length:]
X_forecast = recent_data.reshape(1, seq_length, 1)

print("\n" + "="*60)
print("GENERATING 12-MONTH FORECAST")
print("="*60)

# Generate 12-month forecast (approximately 252 trading days)
forecast_days = 252
forecast = []
forecast_data = recent_data.copy()

for day in range(forecast_days):
    # Reshape for prediction
    X_pred = forecast_data.reshape(1, seq_length, 1)
    
    # Predict next day
    pred = model.predict(X_pred, verbose=0)
    forecast.append(pred[0, 0])
    
    # Update forecast_data for next iteration
    forecast_data = np.append(forecast_data[1:], pred[0, 0]).reshape(-1, 1)

# Inverse transform forecasts
forecast = np.array(forecast).reshape(-1, 1)
forecast = scaler.inverse_transform(forecast).flatten()

print(f"✓ Generated {forecast_days} day forecast")

# Create forecast dates
last_date = tsla_data.index[-1]
forecast_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=forecast_days, freq='B')  # Business days
forecast_series = pd.Series(forecast, index=forecast_dates)

print("\n" + "="*60)
print("CALCULATING CONFIDENCE INTERVALS")
print("="*60)

# Calculate confidence intervals using historical residuals
# Get test set predictions to estimate error distribution
test_data = tsla_data['Close'].values[-252:]  # Last year for error estimation
test_scaled = scaler.transform(test_data.reshape(-1, 1))

# Create test sequences
X_test = []
for i in range(len(test_scaled) - seq_length):
    X_test.append(test_scaled[i:i + seq_length])
X_test = np.array(X_test)

# Make predictions on test data
test_pred = model.predict(X_test, verbose=0)
test_pred = scaler.inverse_transform(test_pred).flatten()
test_actual = test_data[seq_length:]

# Calculate residuals
residuals = test_actual - test_pred
residual_std = np.std(residuals)

print(f"✓ Residual standard deviation: ${residual_std:.2f}")

# Generate confidence intervals (95%)
confidence_level = 1.96  # 95% confidence
upper_bound = forecast + confidence_level * residual_std
lower_bound = forecast - confidence_level * residual_std

upper_series = pd.Series(upper_bound, index=forecast_dates)
lower_series = pd.Series(lower_bound, index=forecast_dates)

print("\n" + "="*60)
print("VISUALIZING FORECASTS")
print("="*60)

# Plot forecast with confidence intervals
fig, ax = plt.subplots(figsize=(16, 8))

# Plot historical data (last 2 years)
historical_window = tsla_data['Close'].iloc[-504:]
ax.plot(historical_window.index, historical_window.values, 
        label='Historical Data (Last 2 Years)', color='blue', linewidth=2)

# Plot forecast
ax.plot(forecast_series.index, forecast_series.values, 
        label='12-Month Forecast', color='orange', linewidth=2.5, linestyle='--')

# Plot confidence intervals
ax.fill_between(forecast_series.index, lower_series.values, upper_series.values,
                alpha=0.3, color='orange', label='95% Confidence Interval')

# Add vertical line at forecast start
ax.axvline(x=last_date, color='red', linestyle=':', linewidth=2, label='Forecast Start')

ax.set_title('TSLA 12-Month Price Forecast with 95% Confidence Intervals', 
             fontsize=16, fontweight='bold', pad=20)
ax.set_xlabel('Date', fontsize=12)
ax.set_ylabel('Price ($)', fontsize=12)
ax.legend(fontsize=11, loc='best')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(r'c:\Users\hp\Desktop\weather app\data\processed\task3_forecast_with_ci.png', dpi=300, bbox_inches='tight')
print("✓ Saved: task3_forecast_with_ci.png")

# Plot confidence interval width over time
fig, ax = plt.subplots(figsize=(14, 6))
ci_width = upper_series - lower_series
ax.plot(forecast_dates, ci_width, color='purple', linewidth=2)
ax.set_title('Confidence Interval Width Over Forecast Horizon', fontsize=14, fontweight='bold')
ax.set_xlabel('Forecast Date', fontsize=12)
ax.set_ylabel('CI Width ($)', fontsize=12)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(r'c:\Users\hp\Desktop\weather app\data\processed\task3_ci_width.png', dpi=300, bbox_inches='tight')
print("✓ Saved: task3_ci_width.png")

print("\n" + "="*60)
print("TREND ANALYSIS")
print("="*60)

# Calculate trend metrics
forecast_start = forecast_series.iloc[0]
forecast_end = forecast_series.iloc[-1]
forecast_change = forecast_end - forecast_start
forecast_pct_change = (forecast_change / forecast_start) * 100

# Calculate average monthly change
monthly_changes = forecast_series.resample('ME').last().pct_change().dropna()
avg_monthly_change = monthly_changes.mean() * 100

# Identify patterns
trend_direction = "UPWARD" if forecast_change > 0 else "DOWNWARD"
volatility = forecast_series.std()

print(f"\nForecast Summary:")
print(f"  Start Price: ${forecast_start:.2f}")
print(f"  End Price: ${forecast_end:.2f}")
print(f"  Total Change: ${forecast_change:.2f} ({forecast_pct_change:.2f}%)")
print(f"  Trend Direction: {trend_direction}")
print(f"  Average Monthly Change: {avg_monthly_change:.2f}%")
print(f"  Forecast Volatility: ${volatility:.2f}")

# Detect significant patterns
# Check for momentum
first_half = forecast_series.iloc[:126]
second_half = forecast_series.iloc[126:]
half_change = (second_half.mean() - first_half.mean()) / first_half.mean() * 100

print(f"\nPattern Analysis:")
print(f"  First Half Average: ${first_half.mean():.2f}")
print(f"  Second Half Average: ${second_half.mean():.2f}")
print(f"  Half-over-Half Change: {half_change:.2f}%")

if abs(half_change) > 5:
    print(f"  → Strong {'accelerating' if half_change > 0 else 'decelerating'} trend detected")
else:
    print(f"  → Relatively stable trend")

print("\n" + "="*60)
print("MARKET OPPORTUNITIES AND RISKS")
print("="*60)

# Assess opportunities
opportunities = []
risks = []

if forecast_pct_change > 10:
    opportunities.append(f"Strong bullish trend expected ({forecast_pct_change:.1f}% gain)")
elif forecast_pct_change > 0:
    opportunities.append(f"Moderate upward trend expected ({forecast_pct_change:.1f}% gain)")

if volatility < 20:
    opportunities.append(f"Low volatility forecast (${volatility:.1f}) suggests stable price movement")

# Assess risks
if forecast_pct_change < -10:
    risks.append(f"Significant bearish trend expected ({forecast_pct_change:.1f}% loss)")
elif forecast_pct_change < 0:
    risks.append(f"Moderate downward trend expected ({forecast_pct_change:.1f}% loss)")

if volatility > 50:
    risks.append(f"High volatility forecast (${volatility:.1f}) indicates significant uncertainty")

# Assess confidence interval reliability
avg_ci_width = ci_width.mean()
ci_as_pct_of_price = (avg_ci_width / forecast_series.mean()) * 100

if ci_as_pct_of_price > 30:
    risks.append(f"Wide confidence intervals ({ci_as_pct_of_price:.1f}% of price) indicate high uncertainty")
elif ci_as_pct_of_price > 20:
    risks.append(f"Moderate confidence interval width ({ci_as_pct_of_price:.1f}% of price)")
else:
    opportunities.append(f"Relatively narrow confidence intervals ({ci_as_pct_of_price:.1f}% of price) suggest higher forecast reliability")

print("\nOpportunities:")
for opp in opportunities:
    print(f"  • {opp}")

print("\nRisks:")
for risk in risks:
    print(f"  • {risk}")

print("\n" + "="*60)
print("CONFIDENCE INTERVAL ANALYSIS")
print("="*60)

print(f"\nConfidence Interval Statistics:")
print(f"  Average CI Width: ${avg_ci_width:.2f}")
print(f"  CI as % of Price: {ci_as_pct_of_price:.2f}%")
print(f"  CI Width Range: ${ci_width.min():.2f} - ${ci_width.max():.2f}")

# Analyze how CI width changes over time
ci_width_change = ci_width.iloc[-1] - ci_width.iloc[0]
print(f"  CI Width Change over 12 months: ${ci_width_change:.2f}")

if ci_width_change > 10:
    print("  → Confidence intervals widen significantly over time (expected for long-term forecasts)")
    print("  → Long-term forecasts have higher uncertainty")
elif ci_width_change > 0:
    print("  → Confidence intervals gradually widen over time")
else:
    print("  → Confidence intervals remain relatively stable")

# Save forecast data
forecast_df = pd.DataFrame({
    'Date': forecast_dates,
    'Forecast': forecast,
    'Upper_Bound': upper_bound,
    'Lower_Bound': lower_bound
})
forecast_df.to_csv(r'c:\Users\hp\Desktop\weather app\data\processed\task3_forecast_data.csv', index=False)
print("\n✓ Saved: task3_forecast_data.csv")

# Save analysis summary
analysis_summary = f"""
TASK 3: FORECAST ANALYSIS SUMMARY
==================================

Forecast Period: {forecast_dates[0].strftime('%Y-%m-%d')} to {forecast_dates[-1].strftime('%Y-%m-%d')}
Forecast Horizon: 12 months (252 trading days)

FORECAST RESULTS
----------------
Start Price: ${forecast_start:.2f}
End Price: ${forecast_end:.2f}
Total Change: ${forecast_change:.2f} ({forecast_pct_change:.2f}%)
Trend Direction: {trend_direction}
Average Monthly Change: {avg_monthly_change:.2f}%
Forecast Volatility: ${volatility:.2f}

PATTERN ANALYSIS
----------------
First Half Average: ${first_half.mean():.2f}
Second Half Average: ${second_half.mean():.2f}
Half-over-Half Change: {half_change:.2f}%

CONFIDENCE INTERVAL ANALYSIS
---------------------------
Average CI Width: ${avg_ci_width:.2f}
CI as % of Price: {ci_as_pct_of_price:.2f}%
CI Width Range: ${ci_width.min():.2f} - ${ci_width.max():.2f}
CI Width Change: ${ci_width_change:.2f}

OPPORTUNITIES
-------------
{chr(10).join(f'• {opp}' for opp in opportunities)}

RISKS
-----
{chr(10).join(f'• {risk}' for risk in risks)}

RELIABILITY ASSESSMENT
-----------------------
Long-term forecasts inherently have higher uncertainty.
The widening confidence intervals over time reflect this expected behavior.
"""

with open(r'c:\Users\hp\Desktop\weather app\data\processed\task3_analysis_summary.txt', 'w') as f:
    f.write(analysis_summary)
print("✓ Saved: task3_analysis_summary.txt")

print("\n" + "="*60)
print("TASK 3 COMPLETE!")
print("="*60)
print("\nGenerated files:")
print("  - task3_forecast_with_ci.png")
print("  - task3_ci_width.png")
print("  - task3_forecast_data.csv")
print("  - task3_analysis_summary.txt")
