import pandas as pd
import numpy as np
import math
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import (
    SelectKBest, f_regression, mutual_info_regression,
    RFE, SelectFromModel, VarianceThreshold
)
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
import warnings
warnings.filterwarnings('ignore')

def prepare_feature_selection_data(df):
    """
    Prepare data for feature selection by creating target variable and removing date
    
    Args:
        df (pd.DataFrame): DataFrame with all features
        
    Returns:
        tuple: (X, y, scaler) - features, target, and fitted scaler
    """
    # Remove date column
    df_temp = df.drop('date', axis=1)
    
    # Create target variable (next day close price)
    y = df_temp['close'].shift(-1)
    df_temp = df_temp.iloc[:-1]  # Remove last row
    y = y.iloc[:-1]
    
    # Remove close price from features to prevent data leakage
    X = df_temp.drop('close', axis=1)
    
    # Handle missing values
    X = X.fillna(0)
    
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    return X, y, X_scaled, scaler

def apply_feature_selection_methods(X, y, X_scaled, k=45):
    """
    Apply multiple feature selection methods and return selected features
    
    Args:
        X (pd.DataFrame): Original features
        y (pd.Series): Target variable
        X_scaled (np.array): Scaled features
        k (int): Number of features to select
        
    Returns:
        list: List of selected feature lists from each method
    """
    methods = {
        'mutual_info': SelectKBest(mutual_info_regression, k=k),
        'f_regression': SelectKBest(f_regression, k=k),
        'RFE_Linear': RFE(estimator=LinearRegression(), n_features_to_select=k),
        'RFE_RF': RFE(estimator=RandomForestRegressor(n_estimators=50, random_state=42), 
                     n_features_to_select=k),
        'SelectFromModel_RF': SelectFromModel(
            estimator=RandomForestRegressor(n_estimators=50, random_state=42), 
            max_features=k
        ),
        'VarianceThreshold': VarianceThreshold(threshold=0.01)
    }
    
    selected_features_list = []
    
    for name, method in methods.items():
        print(f"Applying feature selection method: {name}")
        method.fit(X_scaled, y)
        
        if hasattr(method, 'support_'):
            selected_mask = method.support_
        elif hasattr(method, 'get_support'):
            selected_mask = method.get_support()
        else:
            selected_mask = np.ones(X.shape[1], dtype=bool)
        
        selected_features = X.columns[selected_mask].tolist()
        
        if len(selected_features) > k:
            selected_features = selected_features[:k]
        
        selected_features_list.append(selected_features)
        print(f"Number of features selected by {name}: {len(selected_features)}")
    
    # Add correlation-based selection
    correlations = X.corrwith(y).abs()
    top_corr_features = correlations.nlargest(k).index.tolist()
    selected_features_list.append(top_corr_features)
    print("Number of features selected by Correlation: 45")
    
    return selected_features_list

def find_common_features_all(feature_lists):
    """
    Find features that appear in all feature selection methods
    
    Args:
        feature_lists (list): List of feature lists from different methods
        
    Returns:
        list: Features common to all methods
    """
    if not feature_lists:
        return []
    
    sets = [set(features) for features in feature_lists]
    common = sets[0]
    for s in sets[1:]:
        common = common.intersection(s)
    
    return list(common)

def find_common_features_percentage(feature_lists, min_percentage=80):
    """
    Find features that appear in at least specified percentage of methods
    
    Args:
        feature_lists (list): List of feature lists from different methods
        min_percentage (int): Minimum percentage of methods feature must appear in
        
    Returns:
        list: Features meeting the percentage threshold
    """
    if not feature_lists:
        return []
    
    feature_counts = {}
    total_lists = len(feature_lists)
    
    for features in feature_lists:
        for feature in features:
            feature_counts[feature] = feature_counts.get(feature, 0) + 1
    
    threshold = math.ceil((min_percentage / 100) * total_lists)
    common = [feature for feature, count in feature_counts.items() if count >= threshold]
    
    return common

def perform_feature_selection(df, k=45):
    """
    Complete feature selection pipeline
    
    Args:
        df (pd.DataFrame): DataFrame with all engineered features
        k (int): Number of top features to select
        
    Returns:
        dict: Dictionary containing various feature selection results
    """
    # Prepare data for feature selection
    X, y, X_scaled, scaler = prepare_feature_selection_data(df)
    
    # Apply multiple feature selection methods
    feature_lists = apply_feature_selection_methods(X, y, X_scaled, k)
    
    # Find common features
    common_all = find_common_features_all(feature_lists)
    common_80 = find_common_features_percentage(feature_lists, min_percentage=80)
    
    print(f"\nFeatures common to all methods: {common_all}")
    print(f"Count: {len(common_all)}")
    
    print(f"\nFeatures common to at least 80% of methods: {common_80}")
    print(f"Count: {len(common_80)}")
    
    return {
        'all_methods_results': feature_lists,
        'common_all': common_all,
        'common_80_percent': common_80,
        'scaler': scaler,
        'feature_names': X.columns.tolist()
    }