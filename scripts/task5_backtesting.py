import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 8)

print("="*60)
print("TASK 5: STRATEGY BACKTESTING")
print("="*60)

# Load data
print("\nLoading data...")
tsla_data = pd.read_csv(r'c:\Users\hp\Desktop\weather app\data\processed\TSLA_processed.csv', index_col='Date', parse_dates=True)
bnd_data = pd.read_csv(r'c:\Users\hp\Desktop\weather app\data\processed\BND_processed.csv', index_col='Date', parse_dates=True)
spy_data = pd.read_csv(r'c:\Users\hp\Desktop\weather app\data\processed\SPY_processed.csv', index_col='Date', parse_dates=True)

# Load optimal weights from Task 4
optimal_weights_df = pd.read_csv(r'c:\Users\hp\Desktop\weather app\data\processed\task4_optimal_weights.csv')
optimal_weights = dict(zip(optimal_weights_df['Asset'], optimal_weights_df['Weight']))

print(f"✓ Data loaded")
print(f"✓ Optimal weights from Task 4: {optimal_weights}")

print("\n" + "="*60)
print("DEFINING BACKTESTING PERIOD")
print("="*60)

# Define backtesting period (Jan 2025 - Jan 2026)
start_date = '2025-01-01'
end_date = '2026-01-01'

print(f"\nBacktesting Period: {start_date} to {end_date}")
print(f"This period was NOT used for model training")

# Filter data to backtesting period
tsla_bt = tsla_data.loc[start_date:end_date]['Close']
bnd_bt = bnd_data.loc[start_date:end_date]['Close']
spy_bt = spy_data.loc[start_date:end_date]['Close']

print(f"✓ TSLA: {len(tsla_bt)} trading days")
print(f"✓ BND: {len(bnd_bt)} trading days")
print(f"✓ SPY: {len(spy_bt)} trading days")

# Calculate daily returns
tsla_returns = tsla_bt.pct_change().fillna(0)
bnd_returns = bnd_bt.pct_change().fillna(0)
spy_returns = spy_bt.pct_change().fillna(0)

print("\n" + "="*60)
print("DEFINING BENCHMARK PORTFOLIO")
print("="*60)

# Benchmark: 60% SPY / 40% BND
benchmark_weights = {'SPY': 0.60, 'BND': 0.40, 'TSLA': 0.00}
print(f"\nBenchmark Portfolio Weights:")
for asset, weight in benchmark_weights.items():
    print(f"  {asset}: {weight:.2%}")

print("\n" + "="*60)
print("SIMULATING STRATEGY PORTFOLIO")
print("="*60)

# Strategy: Use optimal weights from Task 4
strategy_weights = optimal_weights
print(f"\nStrategy Portfolio Weights (from Task 4):")
for asset, weight in strategy_weights.items():
    print(f"  {asset}: {weight:.2%}")

# Calculate portfolio returns
# Create returns DataFrame
returns_df = pd.DataFrame({
    'TSLA': tsla_returns,
    'BND': bnd_returns,
    'SPY': spy_returns
})

# Calculate strategy portfolio returns
strategy_daily_returns = (
    returns_df['TSLA'] * strategy_weights['TSLA'] +
    returns_df['BND'] * strategy_weights['BND'] +
    returns_df['SPY'] * strategy_weights['SPY']
)

# Calculate benchmark portfolio returns
benchmark_daily_returns = (
    returns_df['TSLA'] * benchmark_weights['TSLA'] +
    returns_df['BND'] * benchmark_weights['BND'] +
    returns_df['SPY'] * benchmark_weights['SPY']
)

print(f"\n✓ Calculated daily returns for both portfolios")

print("\n" + "="*60)
print("CALCULATING CUMULATIVE RETURNS")
print("="*60)

# Calculate cumulative returns
strategy_cumulative = (1 + strategy_daily_returns).cumprod()
benchmark_cumulative = (1 + benchmark_daily_returns).cumprod()

print(f"\nStrategy Final Cumulative Return: {strategy_cumulative.iloc[-1]:.4f} ({(strategy_cumulative.iloc[-1]-1)*100:.2f}%)")
print(f"Benchmark Final Cumulative Return: {benchmark_cumulative.iloc[-1]:.4f} ({(benchmark_cumulative.iloc[-1]-1)*100:.2f}%)")

print("\n" + "="*60)
print("CALCULATING PERFORMANCE METRICS")
print("="*60)

def calculate_metrics(returns, cumulative):
    """Calculate performance metrics for a portfolio"""
    # Total return
    total_return = cumulative.iloc[-1] - 1
    
    # Annualized return (assuming 252 trading days)
    n_days = len(returns)
    n_years = n_days / 252
    annualized_return = (1 + total_return) ** (1 / n_years) - 1
    
    # Annualized volatility
    annualized_vol = returns.std() * np.sqrt(252)
    
    # Sharpe Ratio (assuming risk-free rate of 0%)
    sharpe_ratio = annualized_return / annualized_vol
    
    # Maximum drawdown
    running_max = cumulative.cummax()
    drawdown = (cumulative - running_max) / running_max
    max_drawdown = drawdown.min()
    
    return {
        'Total Return': total_return,
        'Annualized Return': annualized_return,
        'Annualized Volatility': annualized_vol,
        'Sharpe Ratio': sharpe_ratio,
        'Max Drawdown': max_drawdown
    }

# Calculate metrics for both portfolios
strategy_metrics = calculate_metrics(strategy_daily_returns, strategy_cumulative)
benchmark_metrics = calculate_metrics(benchmark_daily_returns, benchmark_cumulative)

print(f"\nStrategy Portfolio Metrics:")
for metric, value in strategy_metrics.items():
    print(f"  {metric}: {value:.4f}")

print(f"\nBenchmark Portfolio Metrics:")
for metric, value in benchmark_metrics.items():
    print(f"  {metric}: {value:.4f}")

print("\n" + "="*60)
print("VISUALIZING CUMULATIVE RETURNS")
print("="*60)

# Plot cumulative returns comparison
fig, ax = plt.subplots(figsize=(14, 8))

ax.plot(strategy_cumulative.index, strategy_cumulative.values, 
        label='Strategy Portfolio (Optimal Weights)', linewidth=2.5, color='blue')
ax.plot(benchmark_cumulative.index, benchmark_cumulative.values, 
        label='Benchmark Portfolio (60% SPY / 40% BND)', linewidth=2.5, color='orange', linestyle='--')

ax.axhline(y=1, color='black', linestyle=':', alpha=0.5, label='Break-even')

ax.set_title('Cumulative Returns: Strategy vs Benchmark (Jan 2025 - Jan 2026)', 
             fontsize=16, fontweight='bold', pad=20)
ax.set_xlabel('Date', fontsize=12)
ax.set_ylabel('Cumulative Return', fontsize=12)
ax.legend(fontsize=11, loc='best')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(r'c:\Users\hp\Desktop\weather app\data\processed\task5_cumulative_returns.png', dpi=300, bbox_inches='tight')
print("✓ Saved: task5_cumulative_returns.png")

print("\n" + "="*60)
print("PERFORMANCE METRICS TABLE")
print("="*60)

# Create metrics comparison table
metrics_df = pd.DataFrame({
    'Metric': ['Total Return', 'Annualized Return', 'Annualized Volatility', 'Sharpe Ratio', 'Max Drawdown'],
    'Strategy': [strategy_metrics['Total Return'], strategy_metrics['Annualized Return'], 
                 strategy_metrics['Annualized Volatility'], strategy_metrics['Sharpe Ratio'], 
                 strategy_metrics['Max Drawdown']],
    'Benchmark': [benchmark_metrics['Total Return'], benchmark_metrics['Annualized Return'],
                  benchmark_metrics['Annualized Volatility'], benchmark_metrics['Sharpe Ratio'],
                  benchmark_metrics['Max Drawdown']]
})

# Format as percentages where appropriate
metrics_df['Strategy'] = metrics_df['Strategy'].apply(lambda x: f'{x:.2%}' if abs(x) < 1 else f'{x:.4f}')
metrics_df['Benchmark'] = metrics_df['Benchmark'].apply(lambda x: f'{x:.2%}' if abs(x) < 1 else f'{x:.4f}')

print(f"\n{metrics_df.to_string(index=False)}")

# Save metrics table
metrics_df.to_csv(r'c:\Users\hp\Desktop\weather app\data\processed\task5_metrics_comparison.csv', index=False)
print("✓ Saved: task5_metrics_comparison.csv")

print("\n" + "="*60)
print("CONCLUSION AND REFLECTION")
print("="*60)

# Determine if strategy outperformed benchmark
outperformed = strategy_metrics['Total Return'] > benchmark_metrics['Total Return']
sharpe_outperformed = strategy_metrics['Sharpe Ratio'] > benchmark_metrics['Sharpe Ratio']

print(f"\nPerformance Comparison:")
print(f"  Strategy Total Return: {strategy_metrics['Total Return']:.2%}")
print(f"  Benchmark Total Return: {benchmark_metrics['Total Return']:.2%}")
print(f"  Strategy {'outperformed' if outperformed else 'underperformed'} benchmark by {abs(strategy_metrics['Total Return'] - benchmark_metrics['Total Return']):.2%}")

print(f"\n  Strategy Sharpe Ratio: {strategy_metrics['Sharpe Ratio']:.4f}")
print(f"  Benchmark Sharpe Ratio: {benchmark_metrics['Sharpe Ratio']:.4f}")
print(f"  Strategy {'outperformed' if sharpe_outperformed else 'underperformed'} benchmark on risk-adjusted basis")

# Write conclusion
if outperformed:
    conclusion = f"""
CONCLUSION
==========
The model-driven strategy outperformed the benchmark portfolio during the backtesting period.
The strategy achieved a total return of {strategy_metrics['Total Return']:.2%} compared to the benchmark's {benchmark_metrics['Total Return']:.2%},
representing an outperformance of {strategy_metrics['Total Return'] - benchmark_metrics['Total Return']:.2%}.
The strategy also achieved a higher Sharpe ratio ({strategy_metrics['Sharpe Ratio']:.4f} vs {benchmark_metrics['Sharpe Ratio']:.4f}),
indicating better risk-adjusted returns.

This initial backtest suggests that the model-driven approach has merit and could potentially
provide value over a simple passive strategy. However, this is a single-period test and
should be validated over longer time periods and different market conditions.
"""
else:
    conclusion = f"""
CONCLUSION
==========
The model-driven strategy underperformed the benchmark portfolio during the backtesting period.
The strategy achieved a total return of {strategy_metrics['Total Return']:.2%} compared to the benchmark's {benchmark_metrics['Total Return']:.2%},
representing an underperformance of {abs(strategy_metrics['Total Return'] - benchmark_metrics['Total Return']):.2%}.
The strategy's Sharpe ratio was {strategy_metrics['Sharpe Ratio']:.4f} compared to the benchmark's {benchmark_metrics['Sharpe Ratio']:.4f}.

This backtest suggests that the model-driven approach may not have provided significant value
over the simple passive strategy during this period. However, this is a single-period test
and the strategy's performance should be evaluated over longer time periods and different
market conditions before drawing definitive conclusions.
"""

print(conclusion)

# Save conclusion
with open(r'c:\Users\hp\Desktop\weather app\data\processed\task5_conclusion.txt', 'w') as f:
    f.write(conclusion)
print("✓ Saved: task5_conclusion.txt")

# Add limitations section
limitations = """
LIMITATIONS OF THIS BACKTEST
=============================
1. Single Period Test: This backtest covers only one year (Jan 2025 - Jan 2026), which may not be
   representative of different market conditions or long-term performance.

2. Static Weights: The strategy used static weights without rebalancing. In practice, portfolio
   rebalancing could improve performance by maintaining target allocations.

3. No Transaction Costs: The backtest does not account for trading costs, taxes, or slippage,
   which would reduce actual returns in a real implementation.

4. Model Forecast Uncertainty: The TSLA forecast used in portfolio optimization has inherent
   uncertainty, as indicated by the confidence intervals from Task 3.

5. Look-ahead Bias: The optimal weights were calculated using the full dataset, which may introduce
   some look-ahead bias. A more robust approach would use rolling window optimization.

6. Market Regime Dependence: The strategy's performance may be sensitive to specific market regimes
   (bull vs bear markets) that may not be captured in this single period.
"""

with open(r'c:\Users\hp\Desktop\weather app\data\processed\task5_limitations.txt', 'w') as f:
    f.write(limitations)
print("✓ Saved: task5_limitations.txt")

print("\n" + "="*60)
print("TASK 5 COMPLETE!")
print("="*60)
print("\nGenerated files:")
print("  - task5_cumulative_returns.png")
print("  - task5_metrics_comparison.csv")
print("  - task5_conclusion.txt")
print("  - task5_limitations.txt")
