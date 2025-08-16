
This repository contains a modular and scalable machine learning pipeline for forecasting the next-day closing price of Bitcoin. The project leverages a sophisticated feature engineering process, a hybrid feature selection strategy, and an ensemble of high-performance models to deliver robust predictions.

🏛️ **Project Architecture**

This project is organized into a clean, modular architecture to ensure separation of concerns and maintainability. Each component of the machine learning pipeline is handled by a dedicated script:

1. data_collector.py: Responsible for fetching the latest historical Bitcoin price data from the CryptoCompare API and performing initial preprocessing.
2. feature_engineering.py: A comprehensive library that calculates over 65 technical indicators, covering momentum, trend, volume, and volatility.
3. feature_selection.py: Implements an advanced, hybrid strategy to identify the most predictive features for the models.
4. model_trainer.py: Contains the logic for training, evaluating, and comparing multiple ML models, including Random Forest, XGBoost, LightGBM, and an optimized ensemble model.
5. main.py: The main execution script that orchestrates the entire pipeline, from data collection to final prediction.

✨ **Key Features**
- Modular & Scalable: The decoupled architecture makes it easy to update, test, and scale individual components of the system.
- Extensive Feature Engineering: Generates a rich set of over 65 technical indicators to capture complex market dynamics.
- Hybrid Feature Selection: Employs a unique methodology that combines algorithmic selection with domain expertise for superior model performance.
- Multi-Model Ensemble: Trains and evaluates several state-of-the-art models and combines their predictions for a more accurate and reliable forecast.
- End-to-End Pipeline: A fully automated script (main.py) that runs the entire process from data acquisition to generating the next day's price prediction.

🧠 **The Hybrid Feature Selection Strategy**

A key innovation in this project is the feature selection process. Instead of relying solely on automated algorithms, I adopted a hybrid approach to curate the most impactful feature set.

- My process involved three core pillars:
1. Algorithmic Analysis: I programmatically evaluated features using multiple techniques, including mutual information, f-regression, and Recursive Feature Elimination (RFE).
2. Expert Domain Knowledge: I consulted with financial market experts to validate the algorithmically selected features and incorporate indicators that are widely trusted by professional traders.
3. Academic Research: I reviewed recent academic literature to identify features and methodologies that have demonstrated high predictive power in peer-reviewed studies.

This multi-faceted approach allowed me to reduce the initial set of 65+ features to a highly potent set of 32 predictors, ensuring that my models are trained on only the most relevant and robust market signals.

⚙️ **Key Components**
- Feature Engineering: The system incorporates 32 technical indicators:
1. Momentum Indicators: RSI, MACD, Stochastic Oscillator
2. Trend Indicators: Moving Averages (SMA, EMA), Trend Strength
3. Volatility Indicators: Bollinger Bands, ATR
4. Volume Indicators: OBV, Volume-Price Trend
5. Price Action: Lagged prices, daily returns

- Model Selection: Five different algorithms are implemented and compared:
1. Random Forest: Ensemble method resistant to overfitting.
2. XGBoost: Gradient boosting with excellent performance on tabular data.
3. LightGBM: Fast gradient boosting with efficient memory usage.
4. Ridge Regression: Linear model with L2 regularization.
5. Ensemble: Weighted combination of top-performing models.

- Evaluation Metrics
1. Regression Metrics: R², RMSE, MAE for price accuracy.
2. Classification Metrics: Direction accuracy for trading signals.


📈 **Results & Performance**
- The performance of each model was evaluated on the test set. While tree-based models performed well, the linear Ridge Regression model achieved the highest R-squared score, indicating a strong linear relationship in the selected features.

| No. | Model     | RMSE ($) | MAE ($) | R² Score                  | Direction Accuracy (%)   |
|-----|------------------|------------------|------------------|------------------------------------|----------|
| 1   | Ridge           | 2,203.12      | 1,630.29             | 0.965      | 45.33% |
| 2   | Random Forest              | 7,629.51      | 5,881.78             | 0.577  | 51.40% |
| 3   | Ensemble             | 7,781.07    | 5,941.57             | 0.560  | 51.40% |
| 4   | XGBoost        | 8,750.04          | 6,444.54             | 0.443    | 52.80% |
| 5   | LightGBM  | 9,447.64            | 7,400.58             | 0.351               | 57.48%  |

    Best performing model: Ridge Regression
    R-squared score: 0.9650
    Direction accuracy: 45.33%
<img width="800" height="600" alt="model_performance_comparison" src="https://github.com/user-attachments/assets/2625aebd-91e9-4b94-96ee-016329e696a8" />
<img width="800" height="600" alt="Root_Mean_Square_Error_Comparison" src="https://github.com/user-attachments/assets/58842952-9918-4b2c-887f-d13dddb197f2" />
<img width="1600" height="800" alt="Bitcoin_Price_Prediction_Performance" src="https://github.com/user-attachments/assets/53a50204-8f5e-4950-97e1-fd4effce1dc4" />


<br><br>
**Top 10 Features** (from Random Forest): The Random Forest model identified the following features as the most important predictors:
1. BB_Upper (Bollinger Band Upper)
2. close
3. EMA_12 (12-Day Exponential Moving Average)
4. Typical_Price
5. Weighted_Close
6. lowest_low
7. high
8. close_lag_1 (Previous Day's Close)
9. close_lag_2 (Close Price 2 Days Ago)
10. low
<img width="800" height="600" alt="Top_15_Important_Features" src="https://github.com/user-attachments/assets/8ac0dd3c-e85d-4cc0-bdd5-b51eb708ba24" />

🚀 **Future Improvements**
- Implement LSTM and Transformer models for advanced time-series analysis.
- Add sentiment analysis from news and social media.
- Include macroeconomic indicators (e.g., interest rates, inflation).
- Develop real-time trading integration via an exchange API.
- Expand the system to include more cryptocurrency pairs.

📚 **Relevant Academic Papers**

The following papers were consulted during my research and feature selection process:

- [Predicting Bitcoin (BTC) Price in the Context of Economic Theories: A Machine Learning Approac](https://www.mdpi.com/1099-4300/24/10/1487)
- [Optimizing Forecast Accuracy in Cryptocurrency Markets: Evaluating Feature Selection Techniques for Technical Indicators](https://www.techscience.com/cmc/v83n2/60595/html)
- [Predicting Bitcoin Market Trends with Enhanced Technical Indicator Integration and Classification Models](https://arxiv.org/html/2410.06935v1)
- [Using Sentiment and Technical Analysis to Predict Bitcoin with Machine Learning](https://arxiv.org/abs/2410.14532)

Other resources:
- [Multi-Indicator Momentum-Trend Confluence Trading System](https://medium.com/@FMZQuant/multi-indicator-momentum-trend-confluence-trading-system-73b8eb17abad)
- [Volatility Calculations in Python; Estimate the Annualized Volatility of Historical Stock Prices based on Daily, Weekly, Monthly and Annually Closing Prices](https://medium.com/@polanitzer/volatility-calculation-in-python-estimate-the-annualized-volatility-of-historical-stock-prices-db937366a54d)
- [On-Balance Volume (OBV): How It Works and How to Use It](https://www.investopedia.com/terms/o/onbalancevolume.asp)

💻 **How to Run the Project**

    Clone the repository:

    git clone https://github.com/your-username/your-repository-name.git
    cd your-repository-name

    Install dependencies:

    pip install -r requirements.txt

    Run the main pipeline:

    python main.py

    The script will execute all steps and print the final prediction and model performance summary to the console.

⚠️ Disclaimer

This project is for educational and research purposes only and should not be considered financial advice. Cryptocurrency markets are extremely volatile, and any investment decisions should be made with caution and professional guidance.
