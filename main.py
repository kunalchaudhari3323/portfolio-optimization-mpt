import numpy as np

from src.data_fetcher import fetch_stock_data
stocks = ['AAPL', 'MSFT', 'GOOGL', 'AMZN']
prices = fetch_stock_data(stocks, '2020-01-01', '2024-01-01')

# Calculate daily returns
returns = prices.pct_change()

# Remove missing values
returns = returns.dropna()

# Calculate mean returns (expected return)
mean_returns = returns.mean()

# Calculate covariance matrix
cov_matrix = returns.cov()

print("\nCovariance Matrix:\n", cov_matrix)

# Define weights
weights = np.array([0.25, 0.25, 0.25, 0.25])

# Portfolio return
portfolio_return = np.dot(weights, mean_returns)

# Portfolio variance
portfolio_variance = np.dot(weights.T, np.dot(cov_matrix, weights))

# Portfolio risk (standard deviation)
portfolio_std = np.sqrt(portfolio_variance)

print("\nPortfolio Return:", portfolio_return)
print("Portfolio Risk (Std Dev):", portfolio_std)

#Store results
portfolio_returns = []
portfolio_risks = []
portfolio_weights = []

# Number of portfolios
num_portfolios = 5000

for i in range(num_portfolios):
    
    # Generate random weights
    weights = np.random.random(len(stocks))
    weights = weights / np.sum(weights)

    # Portfolio return
    port_return = np.dot(weights, mean_returns)

    # Portfolio risk
    port_variance = np.dot(weights.T, np.dot(cov_matrix, weights))
    port_std = np.sqrt(port_variance)

    # Store results
    portfolio_returns.append(port_return)
    portfolio_risks.append(port_std)
    portfolio_weights.append(weights)

print("\nSample Portfolio Returns:", portfolio_returns[:5])
print("Sample Portfolio Risks:", portfolio_risks[:5])

import pandas as pd
risk_free_rate = 0.0001

# Create DataFrame for portfolios
portfolio_df = pd.DataFrame({
    'Return': portfolio_returns,
    'Risk': portfolio_risks
})

# Sharp ratio
portfolio_df['Sharpe'] = (portfolio_df['Return'] - risk_free_rate) / portfolio_df['Risk']

portfolio_df.to_csv("data/portfolio_results.csv", index=False)

# Show top 5 portfolios with highest returns
print("\nTop 5 Portfolios by Return:\n")
print(portfolio_df.sort_values(by='Return', ascending=False).head())

# Show top 5 portfolios with lowest risk
print("\nTop 5 Portfolios by Lowest Risk:\n")
print(portfolio_df.sort_values(by='Risk', ascending=True).head())

# Find best portfolio
best_portfolio = portfolio_df.loc[portfolio_df['Sharpe'].idxmax()]

# Save Best portfolio results
best_portfolio.to_frame().T.to_csv("data/best_portfolio.csv", index=False)

# Find min risk portfolio
min_risk_portfolio = portfolio_df.loc[portfolio_df['Risk'].idxmin()]

# Get index of best portfolio
best_index = portfolio_df['Sharpe'].idxmax()

best_weights = portfolio_weights[best_index]

print("\nBest Portfolio (Max Sharpe Ratio):\n")
print(best_portfolio)

print("\nOptimal Portfolio Allocation:\n")

for stock, weight in zip(stocks, best_weights):
    print(f"{stock}: {weight:.2%}")

    weights_df = pd.DataFrame({
    'Stock': stocks,
    'Weight': best_weights
})

weights_df.to_csv("data/optimal_weights.csv", index=False)

import matplotlib.pyplot as plt

plt.figure(figsize=(10,6))

# All portfolios
plt.scatter(portfolio_risks, portfolio_returns, 
            c=portfolio_df['Sharpe'], cmap='viridis', alpha=0.6, edgecolors='none')
plt.colorbar(label='Sharpe Ratio')

# Best Sharpe
plt.scatter(best_portfolio['Risk'], best_portfolio['Return'],
            color='red', s=150, edgecolors='black', label='Max Sharpe')

plt.annotate('Max Sharpe',
             (best_portfolio['Risk'], best_portfolio['Return']),
             textcoords="offset points",
             xytext=(10,10),
             ha='center')

# Minimum risk
plt.scatter(min_risk_portfolio['Risk'], min_risk_portfolio['Return'],
            color='blue', s=150, edgecolors='black', label='Min Risk')

plt.annotate('Min Risk',
             (min_risk_portfolio['Risk'], min_risk_portfolio['Return']),
             textcoords="offset points",
             xytext=(10,-15),
             ha='center')

plt.xlabel("Risk (Volatility)", fontsize=13)
plt.ylabel("Expected Return", fontsize=13)
plt.title("Efficient Frontier (Portfolio Optimization)", fontsize=15, fontweight='bold')

plt.legend(fontsize=10)
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()

plt.show()