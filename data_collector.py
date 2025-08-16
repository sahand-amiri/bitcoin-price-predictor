import pandas as pd
import numpy as np
import requests
from datetime import datetime

def fetch_bitcoin_price_data(days=1095):
    """
    Fetches Bitcoin historical price data from CryptoCompare API
    
    Args:
        days (int): Number of days of historical data to fetch
        
    Returns:
        pd.DataFrame: DataFrame containing OHLCV data
    """
    url = f"https://min-api.cryptocompare.com/data/v2/histoday?fsym=BTC&tsym=USD&limit={days}"
    response = requests.get(url)
    
    if response.status_code == 200:
        data = response.json()
        ohlc_data = []
        
        for item in data['Data']['Data']:
            date = datetime.utcfromtimestamp(item['time']).strftime('%Y-%m-%d')
            ohlc_data.append({
                "date": date,
                "open": item['open'],
                "high": item['high'],
                "low": item['low'],
                "close": item['close'],
                "volume": item['volumeto'],
                "value": item['volumefrom']
            })
        return pd.DataFrame(ohlc_data)
    
    return pd.DataFrame()

def preprocess_data(df):
    """
    Preprocesses the raw Bitcoin data by handling dates and duplicates
    
    Args:
        df (pd.DataFrame): Raw Bitcoin data
        
    Returns:
        pd.DataFrame: Cleaned and preprocessed data
    """
    df['date'] = pd.to_datetime(df['date'])
    df.sort_values('date', inplace=True)
    df.drop_duplicates(subset='date', inplace=True)
    df = df.dropna()
    
    return df