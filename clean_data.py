import pandas as pd
import numpy as np

def clean_financial_data(input_path, output_path):
    # Load messy data
    df = pd.read_csv(input_path)
    
    # ---- Date cleaning ----
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    initial_len = len(df)
    df = df.dropna(subset=['Date'])
    print(f"Dropped {initial_len - len(df)} rows due to invalid dates")
    
    df = df.sort_values('Date').reset_index(drop=True)
    df = df.drop_duplicates(subset='Date', keep='first')
    print(f"Removed duplicates, shape now: {df.shape}")
    
    # ---- Price columns ----
    price_cols = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA']
    for col in price_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        df[col] = df[col].interpolate(method='linear')
        df[col] = df[col].fillna(method='ffill').fillna(method='bfill')
        
        # Cap outliers using IQR
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 3 * IQR
        upper_bound = Q3 + 3 * IQR
        df[col] = df[col].clip(lower_bound, upper_bound)
    
    # ---- Volume cleaning ----
    df['Volume'] = pd.to_numeric(df['Volume'], errors='coerce')
    df.loc[df['Volume'] < 0, 'Volume'] = np.nan
    median_vol = df['Volume'].median()
    df['Volume'] = df['Volume'].fillna(median_vol)
    
    df = df.dropna(subset=price_cols)
    
    df.to_csv(output_path, index=False)
    print(f"Cleaned data saved to '{output_path}'")
    return df

if __name__ == "__main__":
    clean_financial_data('financial_data_messy.csv', 'financial_data_cleaned.csv')