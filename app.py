import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

st.set_page_config(page_title="Financial Risk Analyzer", layout="wide")
st.title("📉 Financial Risk Analysis Dashboard")
st.markdown("Interactive risk metrics for a multi‑asset portfolio")

@st.cache_data
def load_data():
    df = pd.read_csv('financial_data_cleaned.csv', parse_dates=['Date'])
    df.set_index('Date', inplace=True)
    return df

df = load_data()
price_cols = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA']

st.sidebar.header("⚙️ Parameters")
selected_stocks = st.sidebar.multiselect("Select stocks", price_cols, default=price_cols)
if not selected_stocks:
    st.warning("Please select at least one stock.")
    st.stop()

min_date = df.index.min()
max_date = df.index.max()
start_date, end_date = st.sidebar.date_input(
    "Date range", [min_date, max_date], min_value=min_date, max_value=max_date
)
if isinstance(start_date, datetime):
    start_date = start_date.date()
if isinstance(end_date, datetime):
    end_date = end_date.date()
mask = (df.index.date >= start_date) & (df.index.date <= end_date)
df_filtered = df.loc[mask, selected_stocks]

if df_filtered.empty:
    st.error("No data available for the selected range.")
    st.stop()

conf_level = st.sidebar.slider("VaR confidence level", 0.90, 0.99, 0.95, 0.01)
alpha = 1 - conf_level
rolling_window = st.sidebar.slider("Rolling window (days)", 30, 252, 60)

st.sidebar.subheader("Portfolio weights")
weight_method = st.sidebar.radio("Weighting scheme", ["Equal", "Custom"])
if weight_method == "Equal":
    weights = np.ones(len(selected_stocks)) / len(selected_stocks)
else:
    weights = []
    for stock in selected_stocks:
        w = st.sidebar.number_input(f"Weight for {stock}", min_value=0.0, max_value=1.0, value=1.0/len(selected_stocks), step=0.05)
        weights.append(w)
    weights = np.array(weights) / np.sum(weights)

returns = df_filtered.pct_change().dropna()
port_returns = returns @ weights

def historical_var(returns, alpha):
    return np.percentile(returns, alpha * 100)

def historical_cvar(returns, alpha):
    var = historical_var(returns, alpha)
    return returns[returns <= var].mean()

col1, col2 = st.columns(2)

with col1:
    st.subheader("📈 Price Evolution")
    fig, ax = plt.subplots(figsize=(10,4))
    df_filtered.plot(ax=ax)
    ax.set_ylabel("Price")
    ax.set_title("Adjusted Close Prices")
    st.pyplot(fig)

with col2:
    st.subheader("📊 Daily Returns Distribution")
    fig, ax = plt.subplots(figsize=(10,4))
    sns.histplot(port_returns, bins=50, kde=True, ax=ax, color='skyblue')
    ax.axvline(historical_var(port_returns, alpha), color='red', linestyle='--', label=f'VaR {conf_level:.0%}')
    ax.axvline(historical_cvar(port_returns, alpha), color='darkred', linestyle='--', label=f'CVaR {conf_level:.0%}')
    ax.set_xlabel("Daily Return")
    ax.legend()
    st.pyplot(fig)

st.subheader("📋 Portfolio Risk Metrics")
var_hist = historical_var(port_returns, alpha)
cvar_hist = historical_cvar(port_returns, alpha)
volatility = port_returns.std() * np.sqrt(252)
sharpe = (port_returns.mean() * 252) / volatility
max_dd = (port_returns.cumsum().expanding().max() - port_returns.cumsum()).max()

metrics = {
    "Historical VaR (daily)": f"{var_hist:.4%}",
    "Historical CVaR (daily)": f"{cvar_hist:.4%}",
    "Annualised Volatility": f"{volatility:.2%}",
    "Annualised Sharpe Ratio": f"{sharpe:.2f}",
    "Maximum Drawdown": f"{max_dd:.2%}",
    "Confidence Level": f"{conf_level:.0%}",
    "Lookback days": len(port_returns)
}
st.table(pd.DataFrame(metrics.items(), columns=["Metric", "Value"]))

st.subheader("🔗 Asset Correlation Matrix")
if len(selected_stocks) > 1:
    corr = returns.corr()
    fig, ax = plt.subplots(figsize=(8,6))
    sns.heatmap(corr, annot=True, cmap='coolwarm', center=0, ax=ax)
    st.pyplot(fig)
else:
    st.info("Select at least two stocks to see correlation heatmap.")

st.subheader("📉 Rolling Value‑at‑Risk")
rolling_var = port_returns.rolling(window=rolling_window).apply(lambda x: historical_var(x, alpha))
fig, ax = plt.subplots(figsize=(12,4))
rolling_var.plot(ax=ax, color='purple')
ax.axhline(y=var_hist, color='red', linestyle='--', label=f'Full‑sample VaR')
ax.set_ylabel(f'VaR ({conf_level:.0%})')
ax.set_title(f'Rolling {rolling_window}‑day Historical VaR')
ax.legend()
st.pyplot(fig)

if st.checkbox("Show cleaned data table"):
    st.dataframe(df_filtered)

st.markdown("---")
st.caption("Risk analysis uses historical simulation. Past performance does not guarantee future results.")