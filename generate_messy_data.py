import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Parameters
np.random.seed(42)
n_days = 500
start_date = datetime(2022, 1, 1)
date_list = [start_date + timedelta(days=i) for i in range(n_days)]

# Tickers
tickers = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA']

# Generate base prices (random walk)
prices = {}
for ticker in tickers:
    price = 100.0
    series = []
    for _ in range(n_days):
        change = np.random.normal(0, 0.02)  # daily return ~2% vol
        price *= (1 + change)
        series.append(price)
    prices[ticker] = series

df = pd.DataFrame(prices, index=date_list)

# --- Introduce messiness ---
# 1. Missing values (random NaNs)
for col in df.columns:
    missing_idx = np.random.choice(df.index, size=int(0.05 * len(df)), replace=False)
    df.loc[missing_idx, col] = np.nan

# 2. Outliers (sudden spikes/drops)
for col in df.columns:
    outlier_idx = np.random.choice(df.index, size=5, replace=False)
    df.loc[outlier_idx, col] = df.loc[outlier_idx, col] * np.random.uniform(1.5, 3.0, size=5)

# 3. Duplicate rows (repeat some dates)
dup_dates = np.random.choice(df.index, size=10, replace=False)
for d in dup_dates:
    df = pd.concat([df, df.loc[[d]]])
# Shuffle to make duplicates non‑adjacent
df = df.sample(frac=1)

# 4. Inconsistent date format (convert some rows to string)
string_date_idx = np.random.choice(df.index, size=8, replace=False)
df = df.reset_index()
df.loc[df['index'].isin(string_date_idx), 'index'] = df.loc[df['index'].isin(string_date_idx), 'index'].dt.strftime('%Y/%m/%d')
# Convert all to string for now (will be fixed in cleaning)
df['index'] = df['index'].astype(str)

# 5. Add a Volume column with negative & missing values
#    FIX: Use float array to allow NaN
volume = np.random.randint(100000, 10000000, size=len(df)).astype(float)
# Negative volumes
neg_idx = np.random.choice(len(volume), size=20, replace=False)
volume[neg_idx] = -volume[neg_idx]
# Missing values (NaN) – now allowed because dtype is float
nan_idx = np.random.choice(len(volume), size=15, replace=False)
volume[nan_idx] = np.nan
df['Volume'] = volume

# Rename index column to 'Date'
df.rename(columns={'index': 'Date'}, inplace=True)

# Save messy CSV
df.to_csv('financial_data_messy.csv', index=False)
print("Messy data saved to 'financial_data_messy.csv'")