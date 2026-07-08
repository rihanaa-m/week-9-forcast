import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pypfopt import EfficientFrontier, risk_models, expected_returns
from pypfopt import plotting
import os

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 8)

print("="*60)
print("TASK 4: PORTFOLIO OPTIMIZATION BASED ON FORECAST")
print("="*60)

# Load data
print("\nLoading data...")
tsla_data = pd.read_csv(r'c:\Users\hp\Desktop\weather app\data\processed\TSLA_processed.csv', index_col='Date', parse_dates=True)
bnd_data = pd.read_csv(r'c:\Users\hp\Desktop\weather app\data\processed\BND_processed.csv', index_col='Date', parse_dates=True)
spy_data = pd.read_csv(r'c:\Users\hp\Desktop\weather app\data\processed\SPY_processed.csv', index_col='Date', parse_dates=True)

# Load forecast data
forecast_df = pd.read_csv(r'c:\Users\hp\Desktop\weather app\data\processed\task3_forecast_data.csv')
forecast_df['Date'] = pd.to_datetime(forecast_df['Date'])
forecast_df.set_index('Date', inplace=True)

print(f"✓ TSLA data loaded: {tsla_data.shape}")
print(f"✓ BND data loaded: {bnd_data.shape}")
print(f"✓ SPY data loaded: {spy_data.shape}")
print(f"✓ Forecast data loaded: {forecast_df.shape}")

print("\n" + "="*60)
print("PREPARING EXPECTED RETURNS")
print("="*60)

# Calculate daily returns for all assets
tsla_returns = tsla_data['Close'].pct_change().dropna()
bnd_returns = bnd_data['Close'].pct_change().dropna()
spy_returns = spy_data['Close'].pct_change().dropna()

# Align dates
common_dates = tsla_returns.index.intersection(bnd_returns.index).intersection(spy_returns.index)
tsla_returns = tsla_returns.loc[common_dates]
bnd_returns = bnd_returns.loc[common_dates]
spy_returns = spy_returns.loc[common_dates]

# Create combined returns DataFrame
returns_df = pd.DataFrame({
    'TSLA': tsla_returns,
    'BND': bnd_returns,
    'SPY': spy_returns
})

print(f"✓ Combined returns created: {returns_df.shape}")

# Calculate expected returns
# TSLA: Use forecast-based expected return
forecast_start = forecast_df['Forecast'].iloc[0]
forecast_end = forecast_df['Forecast'].iloc[-1]
tsla_forecast_return = (forecast_end - forecast_start) / forecast_start
tsla_annual_return = tsla_forecast_return  # This is already for 12 months

# BND and SPY: Use historical average daily returns (annualized)
bnd_annual_return = bnd_returns.mean() * 252
spy_annual_return = spy_returns.mean() * 252

# Create expected returns vector
mu = pd.Series([tsla_annual_return, bnd_annual_return, spy_annual_return], 
                index=['TSLA', 'BND', 'SPY'])

print(f"\nExpected Annual Returns:")
print(f"  TSLA (Forecast-based): {tsla_annual_return:.4f} ({tsla_annual_return*100:.2f}%)")
print(f"  BND (Historical): {bnd_annual_return:.4f} ({bnd_annual_return*100:.2f}%)")
print(f"  SPY (Historical): {spy_annual_return:.4f} ({spy_annual_return*100:.2f}%)")

print("\n" + "="*60)
print("COMPUTING COVARIANCE MATRIX")
print("="*60)

# Calculate sample covariance matrix
S = returns_df.cov() * 252  # Annualized

print(f"\nAnnualized Covariance Matrix:")
print(S)

# Visualize covariance matrix
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(S, annot=True, cmap='coolwarm', center=0, 
            square=True, linewidths=1, cbar_kws={"shrink": 0.8},
            fmt='.6f', ax=ax)
ax.set_title('Annualized Covariance Matrix - Daily Returns', fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig(r'c:\Users\hp\Desktop\weather app\data\processed\task4_covariance_matrix.png', dpi=300, bbox_inches='tight')
print("✓ Saved: task4_covariance_matrix.png")

print("\n" + "="*60)
print("GENERATING EFFICIENT FRONTIER")
print("="*60)

# Create Efficient Frontier
ef = EfficientFrontier(mu, S)

# Calculate efficient frontier
n_points = 100
weights_array = []
returns_array = []
risks_array = []

for target_return in np.linspace(mu.min(), mu.max(), n_points):
    try:
        ef_efficient = EfficientFrontier(mu, S)
        ef_efficient.efficient_return(target_return)
        weights = ef_efficient.clean_weights()
        
        # Calculate portfolio metrics
        portfolio_return = ef_efficient.portfolio_performance()[0]
        portfolio_risk = ef_efficient.portfolio_performance()[1]
        
        weights_array.append(list(weights.values()))
        returns_array.append(portfolio_return)
        risks_array.append(portfolio_risk)
    except:
        continue

weights_array = np.array(weights_array)
returns_array = np.array(returns_array)
risks_array = np.array(risks_array)

print(f"✓ Generated {len(returns_array)} efficient portfolios")

print("\n" + "="*60)
print("FINDING KEY PORTFOLIOS")
print("="*60)

# Maximum Sharpe Ratio Portfolio
ef_sharpe = EfficientFrontier(mu, S)
weights_sharpe = ef_sharpe.max_sharpe()
weights_sharpe_clean = ef_sharpe.clean_weights()
perf_sharpe = ef_sharpe.portfolio_performance()

print(f"\nMaximum Sharpe Ratio Portfolio:")
print(f"  Weights:")
for asset, weight in weights_sharpe_clean.items():
    print(f"    {asset}: {weight:.4f} ({weight*100:.2f}%)")
print(f"  Expected Annual Return: {perf_sharpe[0]:.4f} ({perf_sharpe[0]*100:.2f}%)")
print(f"  Annual Volatility: {perf_sharpe[1]:.4f} ({perf_sharpe[1]*100:.2f}%)")
print(f"  Sharpe Ratio: {perf_sharpe[2]:.4f}")

# Minimum Volatility Portfolio
ef_min_vol = EfficientFrontier(mu, S)
weights_min_vol = ef_min_vol.min_volatility()
weights_min_vol_clean = ef_min_vol.clean_weights()
perf_min_vol = ef_min_vol.portfolio_performance()

print(f"\nMinimum Volatility Portfolio:")
print(f"  Weights:")
for asset, weight in weights_min_vol_clean.items():
    print(f"    {asset}: {weight:.4f} ({weight*100:.2f}%)")
print(f"  Expected Annual Return: {perf_min_vol[0]:.4f} ({perf_min_vol[0]*100:.2f}%)")
print(f"  Annual Volatility: {perf_min_vol[1]:.4f} ({perf_min_vol[1]*100:.2f}%)")
print(f"  Sharpe Ratio: {perf_min_vol[2]:.4f}")

print("\n" + "="*60)
print("VISUALIZING EFFICIENT FRONTIER")
print("="*60)

# Plot Efficient Frontier
fig, ax = plt.subplots(figsize=(14, 8))

# Plot efficient frontier
scatter = ax.scatter(risks_array * 100, returns_array * 100, 
                     c=returns_array / risks_array, cmap='viridis', 
                     s=50, alpha=0.6, label='Efficient Portfolios')

# Plot individual assets
for asset in mu.index:
    ax.scatter(np.sqrt(S.loc[asset, asset]) * 100, mu[asset] * 100,
               s=200, marker='*', label=f'{asset} (Individual)', edgecolors='black')

# Plot key portfolios
ax.scatter(perf_sharpe[1] * 100, perf_sharpe[0] * 100, 
           s=300, marker='^', color='red', label='Max Sharpe Ratio', edgecolors='black', linewidths=2)
ax.scatter(perf_min_vol[1] * 100, perf_min_vol[0] * 100,
           s=300, marker='s', color='green', label='Min Volatility', edgecolors='black', linewidths=2)

# Add colorbar
cbar = plt.colorbar(scatter)
cbar.set_label('Sharpe Ratio', fontsize=11)

ax.set_title('Efficient Frontier - Portfolio Optimization', fontsize=16, fontweight='bold', pad=20)
ax.set_xlabel('Annual Volatility (%)', fontsize=12)
ax.set_ylabel('Expected Annual Return (%)', fontsize=12)
ax.legend(fontsize=10, loc='best')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(r'c:\Users\hp\Desktop\weather app\data\processed\task4_efficient_frontier.png', dpi=300, bbox_inches='tight')
print("✓ Saved: task4_efficient_frontier.png")

print("\n" + "="*60)
print("PORTFOLIO RECOMMENDATION")
print("="*60)

# Compare key portfolios
print(f"\nPortfolio Comparison:")
print(f"{'Metric':<30} {'Max Sharpe':<15} {'Min Volatility':<15}")
print(f"{'-'*60}")
print(f"{'Expected Return (%)':<30} {perf_sharpe[0]*100:<15.2f} {perf_min_vol[0]*100:<15.2f}")
print(f"{'Volatility (%)':<30} {perf_sharpe[1]*100:<15.2f} {perf_min_vol[1]*100:<15.2f}")
print(f"{'Sharpe Ratio':<30} {perf_sharpe[2]:<15.4f} {perf_min_vol[2]:<15.4f}")

# Recommendation
print(f"\nRecommended Portfolio: Maximum Sharpe Ratio Portfolio")
print(f"\nJustification:")
print(f"  The Maximum Sharpe Ratio portfolio offers the best risk-adjusted return.")
print(f"  With a Sharpe ratio of {perf_sharpe[2]:.4f}, it provides superior returns per unit of risk.")
print(f"  This portfolio is suitable for investors seeking to maximize risk-adjusted performance.")
print(f"  The portfolio allocates:")
for asset, weight in weights_sharpe_clean.items():
    print(f"    - {weight*100:.2f}% to {asset}")

# Save portfolio weights
portfolio_weights_df = pd.DataFrame({
    'Asset': list(weights_sharpe_clean.keys()),
    'Weight': list(weights_sharpe_clean.values())
})
portfolio_weights_df.to_csv(r'c:\Users\hp\Desktop\weather app\data\processed\task4_optimal_weights.csv', index=False)
print("\n✓ Saved: task4_optimal_weights.csv")

# Save portfolio metrics
portfolio_metrics_df = pd.DataFrame({
    'Portfolio': ['Max Sharpe Ratio', 'Min Volatility'],
    'Expected_Return': [perf_sharpe[0], perf_min_vol[0]],
    'Volatility': [perf_sharpe[1], perf_min_vol[1]],
    'Sharpe_Ratio': [perf_sharpe[2], perf_min_vol[2]]
})
portfolio_metrics_df.to_csv(r'c:\Users\hp\Desktop\weather app\data\processed\task4_portfolio_metrics.csv', index=False)
print("✓ Saved: task4_portfolio_metrics.csv")

# Save analysis summary
analysis_summary = f"""
TASK 4: PORTFOLIO OPTIMIZATION SUMMARY
========================================

EXPECTED RETURNS (ANNUALIZED)
-----------------------------
TSLA (Forecast-based): {tsla_annual_return:.4f} ({tsla_annual_return*100:.2f}%)
BND (Historical): {bnd_annual_return:.4f} ({bnd_annual_return*100:.2f}%)
SPY (Historical): {spy_annual_return:.4f} ({spy_annual_return*100:.2f}%)

COVARIANCE MATRIX
----------------
{S.to_string()}

MAXIMUM SHARPE RATIO PORTFOLIO
------------------------------
Weights:
{chr(10).join(f'  {asset}: {weight:.4f} ({weight*100:.2f}%)' for asset, weight in weights_sharpe_clean.items())}

Expected Annual Return: {perf_sharpe[0]:.4f} ({perf_sharpe[0]*100:.2f}%)
Annual Volatility: {perf_sharpe[1]:.4f} ({perf_sharpe[1]*100:.2f}%)
Sharpe Ratio: {perf_sharpe[2]:.4f}

MINIMUM VOLATILITY PORTFOLIO
----------------------------
Weights:
{chr(10).join(f'  {asset}: {weight:.4f} ({weight*100:.2f}%)' for asset, weight in weights_min_vol_clean.items())}

Expected Annual Return: {perf_min_vol[0]:.4f} ({perf_min_vol[0]*100:.2f}%)
Annual Volatility: {perf_min_vol[1]:.4f} ({perf_min_vol[1]*100:.2f}%)
Sharpe Ratio: {perf_min_vol[2]:.4f}

RECOMMENDATION
--------------
Recommended Portfolio: Maximum Sharpe Ratio Portfolio

Justification:
The Maximum Sharpe Ratio portfolio offers the best risk-adjusted return.
With a Sharpe ratio of {perf_sharpe[2]:.4f}, it provides superior returns per unit of risk.
This portfolio is suitable for investors seeking to maximize risk-adjusted performance.
The portfolio allocates:
{chr(10).join(f'- {weight*100:.2f}% to {asset}' for asset, weight in weights_sharpe_clean.items())}
"""

with open(r'c:\Users\hp\Desktop\weather app\data\processed\task4_analysis_summary.txt', 'w') as f:
    f.write(analysis_summary)
print("✓ Saved: task4_analysis_summary.txt")

print("\n" + "="*60)
print("TASK 4 COMPLETE!")
print("="*60)
print("\nGenerated files:")
print("  - task4_covariance_matrix.png")
print("  - task4_efficient_frontier.png")
print("  - task4_optimal_weights.csv")
print("  - task4_portfolio_metrics.csv")
print("  - task4_analysis_summary.txt")
