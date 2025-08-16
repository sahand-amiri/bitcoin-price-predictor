import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

# Pre-selected optimal features based on domain expertise and feature selection
SELECTED_FEATURES = [
    'high', 'K_percent', 'Weighted_Close', 'SMA_10', 'EMA_26',
    'close_lag_2', 'close_lag_3', 'D_percent', 'RSI', 'SMA_20', 'low',
    'MACD_Histogram', 'lowest_low', 'BB_Lower', 'close_lag_1',
    'Typical_Price', 'volume_price_trend', 'EMA_12', 'return_lag_1', 'MACD',
    'close', 'trend_strength', 'MACD_Signal', 'Daily_Return', 'ATR',
    'BB_Upper', 'volume', 'close_lag_5', 'BB_Middle', 'volatility_20',
    'open', 'OBV'
]

def prepare_training_data(df, target_col='close', features=SELECTED_FEATURES):
    """
    Prepare dataset for machine learning model training
    
    Args:
        df (pd.DataFrame): DataFrame with all features
        target_col (str): Name of target column
        features (list): List of feature names to use
        
    Returns:
        tuple: (X, y) - features and target variable
    """
    # Create target variable for next day price prediction
    df['target'] = df[target_col].shift(-1)
    
    # Select features and remove rows with missing values
    data = df[features + ['target']].dropna()
    
    X = data[features]
    y = data['target']
    
    return X, y

def evaluate_model_performance(y_true, y_pred, model_name):
    """
    Comprehensive model evaluation with multiple metrics
    
    Args:
        y_true (array): True target values
        y_pred (array): Predicted values
        model_name (str): Name of the model for display
        
    Returns:
        dict: Dictionary containing evaluation metrics
    """
    # Convert to numpy arrays and ensure proper shape
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    
    # Ensure both arrays have the same length
    min_len = min(len(y_true), len(y_pred))
    y_true = y_true[:min_len]
    y_pred = y_pred[:min_len]
    
    # Calculate regression metrics
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    # Calculate directional accuracy for trading signals
    if len(y_true) > 1:
        direction_actual = np.diff(y_true) > 0
        direction_pred = np.diff(y_pred) > 0
        direction_accuracy = np.mean(direction_actual == direction_pred) * 100
    else:
        direction_accuracy = 0
    
    print(f"\n=== {model_name} Performance ===")
    print(f"RMSE: ${rmse:.2f}")
    print(f"MAE: ${mae:.2f}")
    print(f"R-squared: {r2:.4f}")
    print(f"Direction Accuracy: {direction_accuracy:.2f}%")
    
    return {
        'RMSE': rmse, 
        'MAE': mae, 
        'R2': r2, 
        'Direction_Acc': direction_accuracy
    }

def train_random_forest(X_train, y_train, X_test, y_test):
    """
    Train and evaluate Random Forest model
    
    Args:
        X_train, y_train: Training data
        X_test, y_test: Testing data
        
    Returns:
        tuple: (model, predictions, metrics, feature_importance)
    """
    print("\n" + "="*50)
    print("Training Random Forest model...")
    print("="*50)
    
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = evaluate_model_performance(y_test, predictions, "Random Forest")
    
    # Extract feature importance
    feature_importance = pd.DataFrame({
        'feature': X_train.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\nTop 10 Most Important Features:")
    print(feature_importance.head(10))
    
    return model, predictions, metrics, feature_importance

def train_xgboost(X_train_scaled, y_train, X_test_scaled, y_test):
    """
    Train and evaluate XGBoost model
    
    Args:
        X_train_scaled, y_train: Scaled training data
        X_test_scaled, y_test: Scaled testing data
        
    Returns:
        tuple: (model, predictions, metrics)
    """
    print("\n" + "="*50)
    print("Training XGBoost model...")
    print("="*50)
    
    model = xgb.XGBRegressor(
        n_estimators=300,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train_scaled, y_train)
    predictions = model.predict(X_test_scaled)
    metrics = evaluate_model_performance(y_test, predictions, "XGBoost")
    
    return model, predictions, metrics

def train_lightgbm(X_train_scaled, y_train, X_test_scaled, y_test):
    """
    Train and evaluate LightGBM model
    
    Args:
        X_train_scaled, y_train: Scaled training data
        X_test_scaled, y_test: Scaled testing data
        
    Returns:
        tuple: (model, predictions, metrics)
    """
    print("\n" + "="*50)
    print("Training LightGBM model...")
    print("="*50)
    
    lgb_train = lgb.Dataset(X_train_scaled, label=y_train)
    lgb_valid = lgb.Dataset(X_test_scaled, label=y_test, reference=lgb_train)
    
    lgb_params = {
        'objective': 'regression',
        'metric': 'rmse',
        'boosting_type': 'gbdt',
        'num_leaves': 31,
        'learning_rate': 0.05,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'verbose': -1,
        'random_state': 42
    }
    
    model = lgb.train(
        lgb_params,
        lgb_train,
        valid_sets=[lgb_valid],
        num_boost_round=1000,
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)]
    )
    
    predictions = model.predict(X_test_scaled, num_iteration=model.best_iteration)
    metrics = evaluate_model_performance(y_test, predictions, "LightGBM")
    
    return model, predictions, metrics

def train_ridge_regression(X_train_scaled, y_train, X_test_scaled, y_test):
    """
    Train and evaluate Ridge Regression model
    
    Args:
        X_train_scaled, y_train: Scaled training data
        X_test_scaled, y_test: Scaled testing data
        
    Returns:
        tuple: (model, predictions, metrics)
    """
    print("\n" + "="*50)
    print("Training Ridge Regression model...")
    print("="*50)
    
    model = Ridge(alpha=1.0, random_state=42)
    model.fit(X_train_scaled, y_train)
    predictions = model.predict(X_test_scaled)
    metrics = evaluate_model_performance(y_test, predictions, "Ridge Regression")
    
    return model, predictions, metrics

def create_ensemble_model(rf_pred, xgb_pred, lgb_pred, ridge_pred, y_test):
    """
    Create ensemble model by combining predictions with weighted average
    
    Args:
        rf_pred, xgb_pred, lgb_pred, ridge_pred: Individual model predictions
        y_test: True target values
        
    Returns:
        tuple: (ensemble_predictions, metrics)
    """
    print("\n" + "="*50)
    print("Creating ensemble model...")
    print("="*50)
    
    # Ensure all predictions have the same length
    min_len = min(len(rf_pred), len(xgb_pred), len(lgb_pred), len(ridge_pred))
    
    ensemble_pred = (
        0.25 * rf_pred[:min_len] + 
        0.35 * xgb_pred[:min_len] + 
        0.30 * lgb_pred[:min_len] +
        0.10 * ridge_pred[:min_len]
    )
    
    metrics = evaluate_model_performance(y_test[:min_len], ensemble_pred, "Ensemble Model")
    
    return ensemble_pred, metrics

def train_all_models(df):
    """
    Complete model training pipeline for all algorithms
    
    Args:
        df (pd.DataFrame): DataFrame with all features
        
    Returns:
        dict: Complete results including models, predictions, and metrics
    """
    print("Preparing dataset for training...")
    X, y = prepare_training_data(df)
    
    # Check for missing features
    missing_features = [f for f in SELECTED_FEATURES if f not in df.columns]
    if missing_features:
        print(f"Warning: Missing features detected: {missing_features}")
        available_features = [f for f in SELECTED_FEATURES if f in df.columns]
        X, y = prepare_training_data(df, features=available_features)
    
    print(f"Using {len(X.columns)} features for model training")
    print(f"Dataset dimensions: {X.shape}")
    
    # Time series split to maintain temporal order
    split_index = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
    y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]
    
    # Feature scaling using robust scaler to handle outliers
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"Training set size: {X_train.shape}")
    print(f"Testing set size: {X_test.shape}")
    
    # Train all models
    results = {}
    
    # Random Forest
    rf_model, rf_pred, rf_metrics, feature_importance = train_random_forest(
        X_train, y_train, X_test, y_test
    )
    results['Random Forest'] = {
        'model': rf_model, 
        'predictions': rf_pred, 
        'metrics': rf_metrics,
        'feature_importance': feature_importance
    }
    
    # XGBoost
    xgb_model, xgb_pred, xgb_metrics = train_xgboost(
        X_train_scaled, y_train, X_test_scaled, y_test
    )
    results['XGBoost'] = {
        'model': xgb_model, 
        'predictions': xgb_pred, 
        'metrics': xgb_metrics
    }
    
    # LightGBM
    lgb_model, lgb_pred, lgb_metrics = train_lightgbm(
        X_train_scaled, y_train, X_test_scaled, y_test
    )
    results['LightGBM'] = {
        'model': lgb_model, 
        'predictions': lgb_pred, 
        'metrics': lgb_metrics
    }
    
    # Ridge Regression
    ridge_model, ridge_pred, ridge_metrics = train_ridge_regression(
        X_train_scaled, y_train, X_test_scaled, y_test
    )
    results['Ridge'] = {
        'model': ridge_model, 
        'predictions': ridge_pred, 
        'metrics': ridge_metrics
    }
    
    # Ensemble Model
    ensemble_pred, ensemble_metrics = create_ensemble_model(
        rf_pred, xgb_pred, lgb_pred, ridge_pred, y_test
    )
    results['Ensemble'] = {
        'predictions': ensemble_pred, 
        'metrics': ensemble_metrics
    }
    
    # Create results summary
    results_df = pd.DataFrame({
        model: data['metrics'] for model, data in results.items()
    }).T.round(3)
    
    print("\n" + "="*60)
    print("MODEL PERFORMANCE COMPARISON")
    print("="*60)
    print(results_df)
    
    # Find best model
    best_model = results_df['R2'].idxmax()
    print(f"\nBest performing model: {best_model}")
    print(f"R-squared score: {results_df.loc[best_model, 'R2']:.4f}")
    print(f"Direction accuracy: {results_df.loc[best_model, 'Direction_Acc']:.2f}%")
    
    return {
        'results': results,
        'results_df': results_df,
        'best_model': best_model,
        'test_data': {'X_test': X_test, 'y_test': y_test},
        'scaled_data': {'X_test_scaled': X_test_scaled},
        'scaler': scaler
    }

def predict_next_day_price(trained_models, latest_data):
    """
    Generate next day price predictions using all trained models
    
    Args:
        trained_models (dict): Dictionary containing all trained models
        latest_data (dict): Latest feature data for prediction
        
    Returns:
        dict: Individual and ensemble predictions
    """
    print("\n" + "="*50)
    print("NEXT DAY PRICE PREDICTION")
    print("="*50)
    
    # Get the latest features
    X_test = trained_models['test_data']['X_test']
    X_test_scaled = trained_models['scaled_data']['X_test_scaled']
    y_test = trained_models['test_data']['y_test']
    
    last_features_scaled = X_test_scaled[-1].reshape(1, -1)
    last_features_original = X_test.iloc[-1:].values
    
    # Generate predictions from each model
    predictions = {}
    predictions['XGBoost'] = trained_models['results']['XGBoost']['model'].predict(last_features_scaled)[0]
    predictions['LightGBM'] = trained_models['results']['LightGBM']['model'].predict(last_features_scaled)[0]
    predictions['Random Forest'] = trained_models['results']['Random Forest']['model'].predict(last_features_original)[0]
    predictions['Ridge'] = trained_models['results']['Ridge']['model'].predict(last_features_scaled)[0]
    
    # Calculate ensemble prediction
    predictions['Ensemble'] = sum(predictions.values()) / len(predictions)
    
    current_price = y_test.iloc[-1]
    price_change = ((predictions['Ensemble'] - current_price) / current_price) * 100
    
    print(f"Current Bitcoin Price: ${current_price:.2f}")
    print(f"Predicted Price Tomorrow: ${predictions['Ensemble']:.2f}")
    print(f"Predicted Change: {price_change:+.2f}%")
    
    print(f"\nIndividual Model Predictions:")
    for model, price in predictions.items():
        if model != 'Ensemble':
            print(f"{model}: ${price:.2f}")
    
    # Generate trading signal
    if price_change > 1:
        signal = "STRONG BUY (Price Expected to Rise Significantly)"
    elif price_change > 0:
        signal = "BUY (Price Expected to Rise)"
    elif price_change < -1:
        signal = "SELL (Price Expected to Fall)"
    else:
        signal = "HOLD (Price Expected to be Stable)"
    
    print(f"\nTrading Signal: {signal}")
    
    return {
        'predictions': predictions,
        'current_price': current_price,
        'price_change': price_change,
        'signal': signal
    }