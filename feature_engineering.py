import pandas as pd
import numpy as np

def calculate_rsi(prices, window=14):
    """
    Calculate Relative Strength Index (RSI) for given price series
    
    Args:
        prices (pd.Series): Price series
        window (int): RSI calculation window
        
    Returns:
        pd.Series: RSI values
    """
    delta = prices.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def calculate_moving_averages(df):
    """
    Calculate various moving averages for price analysis
    
    Args:
        df (pd.DataFrame): DataFrame with price data
        
    Returns:
        pd.DataFrame: DataFrame with added moving average columns
    """
    # Simple Moving Averages
    df['SMA_10'] = df['close'].rolling(window=10).mean()
    df['SMA_20'] = df['close'].rolling(window=20).mean()
    
    # Exponential Moving Averages
    df['EMA_12'] = df['close'].ewm(span=12).mean()
    df['EMA_26'] = df['close'].ewm(span=26).mean()
    
    return df

def calculate_macd(df):
    """
    Calculate MACD (Moving Average Convergence Divergence) indicators
    
    Args:
        df (pd.DataFrame): DataFrame with EMA values
        
    Returns:
        pd.DataFrame: DataFrame with MACD indicators
    """
    df['MACD'] = df['EMA_12'] - df['EMA_26']
    df['MACD_Signal'] = df['MACD'].ewm(span=9).mean()
    df['MACD_Histogram'] = df['MACD'] - df['MACD_Signal']
    
    return df

def calculate_stochastic_oscillator(df):
    """
    Calculate Stochastic Oscillator %K and %D values
    
    Args:
        df (pd.DataFrame): DataFrame with price data
        
    Returns:
        pd.DataFrame: DataFrame with Stochastic values
    """
    df['lowest_low'] = df['low'].rolling(window=14).min()
    df['highest_high'] = df['high'].rolling(window=14).max()
    df['K_percent'] = 100 * ((df['close'] - df['lowest_low']) / (df['highest_high'] - df['lowest_low']))
    df['D_percent'] = df['K_percent'].rolling(window=3).mean()
    
    return df

def calculate_volume_indicators(df):
    """
    Calculate volume-based technical indicators
    
    Args:
        df (pd.DataFrame): DataFrame with price and volume data
        
    Returns:
        pd.DataFrame: DataFrame with volume indicators
    """
    # On-Balance Volume
    df['OBV'] = (np.sign(df['close'].diff()) * df['volume']).fillna(0).cumsum()
    
    # Volume Moving Average
    df['Volume_MA'] = df['volume'].rolling(window=20).mean()
    
    # Volume Rate of Change
    df['Volume_ROC'] = df['volume'].pct_change(periods=10)
    
    return df

def calculate_bollinger_bands(df):
    """
    Calculate Bollinger Bands for price volatility analysis
    
    Args:
        df (pd.DataFrame): DataFrame with price data
        
    Returns:
        pd.DataFrame: DataFrame with Bollinger Band indicators
    """
    df['BB_Middle'] = df['close'].rolling(window=20).mean()
    df['BB_std'] = df['close'].rolling(window=20).std()
    df['BB_Upper'] = df['BB_Middle'] + (df['BB_std'] * 2)
    df['BB_Lower'] = df['BB_Middle'] - (df['BB_std'] * 2)
    df['BB_Width'] = (df['BB_Upper'] - df['BB_Lower']) / df['BB_Middle']
    
    return df

def calculate_atr(df):
    """
    Calculate Average True Range (ATR) for volatility measurement
    
    Args:
        df (pd.DataFrame): DataFrame with OHLC data
        
    Returns:
        pd.DataFrame: DataFrame with ATR values
    """
    df['TR'] = np.maximum(df['high'] - df['low'], 
                         np.maximum(abs(df['high'] - df['close'].shift(1)),
                                   abs(df['low'] - df['close'].shift(1))))
    df['ATR'] = df['TR'].rolling(window=14).mean()
    
    return df

def calculate_price_features(df):
    """
    Calculate basic price-based features and returns
    
    Args:
        df (pd.DataFrame): DataFrame with OHLC data
        
    Returns:
        pd.DataFrame: DataFrame with price features
    """
    # Daily returns
    df['Daily_Return'] = df['close'].pct_change()
    
    # Price volatility measures
    df['HL_PCT'] = (df['high'] - df['low']) / df['low']
    df['OC_PCT'] = (df['close'] - df['open']) / df['open']
    
    # Price calculations
    df['Typical_Price'] = (df['high'] + df['low'] + df['close']) / 3
    df['Weighted_Close'] = (df['high'] + df['low'] + 2 * df['close']) / 4
    
    return df

def create_lagged_features(df):
    """
    Create lagged price and volume features for time series modeling
    
    Args:
        df (pd.DataFrame): DataFrame with price and volume data
        
    Returns:
        pd.DataFrame: DataFrame with lagged features
    """
    # Lagged price features
    for lag in [1, 2, 3, 5, 7]:
        df[f'close_lag_{lag}'] = df['close'].shift(lag)
        df[f'volume_lag_{lag}'] = df['volume'].shift(lag)
    
    # Lagged return features
    for lag in [1, 2, 3]:
        df[f'return_lag_{lag}'] = df['Daily_Return'].shift(lag)
    
    return df

def create_time_features(df):
    """
    Extract time-based features from date column
    
    Args:
        df (pd.DataFrame): DataFrame with date column
        
    Returns:
        pd.DataFrame: DataFrame with time features
    """
    df['Day_of_Week'] = df['date'].dt.dayofweek
    df['Month'] = df['date'].dt.month
    df['Quarter'] = df['date'].dt.quarter
    
    return df

def calculate_advanced_features(df):
    """
    Calculate advanced price action and market microstructure features
    
    Args:
        df (pd.DataFrame): DataFrame with basic indicators
        
    Returns:
        pd.DataFrame: DataFrame with advanced features
    """
    # Price momentum and acceleration
    df['price_momentum'] = df['close'].pct_change(periods=10)
    df['price_acceleration'] = df['price_momentum'].diff()
    
    # Volume-price relationship
    df['volume_price_trend'] = df['volume'] * ((df['close'] - df['close'].shift(1)) / df['close'].shift(1))
    df['volume_price_trend_ma'] = df['volume_price_trend'].rolling(window=10).mean()
    
    # Volatility clustering
    df['volatility_20'] = df['Daily_Return'].rolling(window=20).std()
    df['volatility_ratio'] = df['ATR'] / df['volatility_20']
    
    # Market regime indicators
    df['trend_strength'] = (df['close'] - df['SMA_20']) / df['SMA_20']
    df['trend_consistency'] = df['Daily_Return'].rolling(window=10).apply(lambda x: sum(x > 0) / len(x))
    
    # Support and resistance levels
    df['distance_from_high'] = (df['highest_high'] - df['close']) / df['close']
    df['distance_from_low'] = (df['close'] - df['lowest_low']) / df['close']
    
    # Fibonacci retracement levels
    df['fib_38.2'] = df['lowest_low'] + 0.382 * (df['highest_high'] - df['lowest_low'])
    df['fib_50'] = df['lowest_low'] + 0.5 * (df['highest_high'] - df['lowest_low'])
    df['fib_61.8'] = df['lowest_low'] + 0.618 * (df['highest_high'] - df['lowest_low'])
    
    # Market microstructure proxies
    df['bid_ask_proxy'] = df['HL_PCT']
    df['price_efficiency'] = abs(df['close'] - df['Typical_Price']) / df['close']
    
    return df

def engineer_all_features(df):
    """
    Apply all feature engineering functions to create complete feature set
    
    Args:
        df (pd.DataFrame): Raw preprocessed DataFrame
        
    Returns:
        pd.DataFrame: DataFrame with all engineered features
    """
    df = calculate_moving_averages(df)
    df = calculate_macd(df)
    df['RSI'] = calculate_rsi(df['close'])
    df = calculate_stochastic_oscillator(df)
    df = calculate_volume_indicators(df)
    df = calculate_bollinger_bands(df)
    df = calculate_atr(df)
    df = calculate_price_features(df)
    df = create_lagged_features(df)
    df = create_time_features(df)
    df = calculate_advanced_features(df)
    
    # Remove rows with NaN values
    df = df.dropna()
    
    return df