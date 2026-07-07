import yfinance as yf
import pandas as pd
import os

# Define assets and date range
tickers = ['TSLA', 'BND', 'SPY']
start_date = '2015-01-01'
end_date = '2026-06-30'

print(f"Fetching data for {tickers} from {start_date} to {end_date}")

# Create directories
os.makedirs(r'c:\Users\hp\Desktop\weather app\data\raw', exist_ok=True)
os.makedirs(r'c:\Users\hp\Desktop\weather app\data\processed', exist_ok=True)

# Fetch data for each ticker
data_dict = {}
for ticker in tickers:
    print(f"\nDownloading {ticker}...")
    try:
        data = yf.download(ticker, start=start_date, end=end_date)
        data_dict[ticker] = data
        print(f"{ticker}: {len(data)} rows downloaded")
        print(f"Date range: {data.index.min()} to {data.index.max()}")
        
        # Save raw data - flatten multi-index columns and reset index
        data_flat = data.copy()
        data_flat.columns = data_flat.columns.droplevel(0)  # Remove ticker level
        data_flat = data_flat.reset_index()  # Make Date a column
        # Rename columns to standard names
        data_flat.columns = ['Date', 'Close', 'High', 'Low', 'Open', 'Volume']
        data_flat.to_csv(f'c:\\Users\\hp\\Desktop\\weather app\\data\\raw\\{ticker}_raw.csv', index=False)
        print(f"Saved {ticker}_raw.csv")
        
        # Display sample
        print(f"\n{ticker} - First 3 rows:")
        print(data.head(3))
        print(f"\n{ticker} - Last 3 rows:")
        print(data.tail(3))
        
    except Exception as e:
        print(f"Error downloading {ticker}: {e}")

print("\n" + "="*60)
print("Data extraction complete!")
print("="*60)
print(f"\nFiles saved to data/raw/ directory:")
for ticker in tickers:
    print(f"  - {ticker}_raw.csv")
