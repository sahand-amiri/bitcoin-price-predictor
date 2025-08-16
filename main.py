"""
Bitcoin Price Prediction System
A comprehensive machine learning approach to forecasting Bitcoin prices
using technical indicators and multiple ML algorithms.
"""

import warnings
warnings.filterwarnings('ignore')

from data_collector import fetch_bitcoin_price_data, preprocess_data
from feature_engineering import engineer_all_features
from feature_selection import perform_feature_selection
from model_trainer import train_all_models, predict_next_day_price
from visualizer import create_all_visualizations, print_final_summary

def main():
    """
    Main execution pipeline for Bitcoin price prediction system
    """
    print("="*60)
    print("BITCOIN PRICE PREDICTION SYSTEM")
    print("="*60)
    
    # Step 1: Data Collection
    print("\n1. Fetching Bitcoin price data...")
    df = fetch_bitcoin_price_data(days=1095)  # 3 years of data
    
    if df.empty:
        print("Error: Failed to fetch Bitcoin data")
        return
    
    print(f"Successfully fetched {len(df)} days of Bitcoin data")
    
    # Step 2: Data Preprocessing
    print("\n2. Preprocessing data...")
    df = preprocess_data(df)
    print(f"Data preprocessed. Final dataset size: {len(df)} rows")
    
    # Step 3: Feature Engineering
    print("\n3. Engineering technical indicators...")
    df = engineer_all_features(df)
    print(f"Feature engineering complete. Total features: {len(df.columns)}")
    
    # Step 4: Feature Selection (Optional - for analysis)
    print("\n4. Analyzing feature importance...")
    feature_selection_results = perform_feature_selection(df)
    print("Feature selection analysis complete.")
    
    # Step 5: Model Training
    print("\n5. Training machine learning models...")
    trained_models = train_all_models(df)
    print("Model training complete.")
    
    # Step 6: Price Prediction
    print("\n6. Generating price predictions...")
    price_predictions = predict_next_day_price(trained_models, df)
    
    # Step 7: Visualization and Analysis
    print("\n7. Creating visualization charts...")
    create_all_visualizations(trained_models)
    
    # Step 8: Final Summary
    print_final_summary(trained_models)
    
    print("\n" + "="*60)
    print("ANALYSIS COMPLETE")
    print("="*60)
    print("All charts have been generated and displayed.")
    print("Check the console output for detailed performance metrics.")
    
    return {
        'data': df,
        'models': trained_models,
        'predictions': price_predictions,
        'feature_analysis': feature_selection_results
    }

if __name__ == "__main__":
    results = main()