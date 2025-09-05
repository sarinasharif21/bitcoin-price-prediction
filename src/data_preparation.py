# data_preparation.py

import pandas as pd
import numpy as np

def load_and_prepare_data(csv_path):
    """
    Reads the CSV file, cleans the data, and creates new features.
    
    Parameters:
        csv_path (str): Path to the CSV file containing Bitcoin data.
        
    Returns:
        pd.DataFrame: Cleaned and prepared DataFrame with new features.
    """
    
    # 1. Read the CSV file
    df = pd.read_csv(csv_path)
    
    # 2. Clean 'Vol.' column and convert to numeric
    df["Vol."] = (
        df["Vol."]
        .astype(str)
        .str.replace('K','')
        .str.replace('k','')
        .str.replace(',','')
        .str.replace('M','')
        .str.replace('B','')
    )
    df["Vol."] = pd.to_numeric(df["Vol."], errors='coerce')
    
    # 3. Ensure numeric columns are float
    numeric_cols = ['Open', 'High', 'Low', 'Close', 'Vol.']
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # 4. Extract year, month, day from Date
    df['Date'] = pd.to_datetime(df['Date'])
    df['year'] = df['Date'].dt.year
    df['month'] = df['Date'].dt.month
    df['day'] = df['Date'].dt.day
    
    # 5. Create new features for modeling
    df['open-close'] = df['Open'] - df['Close']
    df['high-low'] = df['High'] - df['Low']
    df['is_quarter_end'] = np.where(df['month'] % 3 == 0, 1, 0)
    
    # 6. Create 'target' column to predict next day's price movement
    df['target'] = np.where(df['Close'].shift(-1) > df['Close'], 1, 0)
    
    # Return the prepared DataFrame
    return df
