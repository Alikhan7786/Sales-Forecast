# End-to-End Time Series Forecasting System with API

## Project Overview

This project is a production-style Time Series Forecasting System developed for forecasting the next 8 weeks of sales for each state using historical sales data.

The system trains and compares multiple forecasting models, automatically selects the best performing model based on RMSE, and exposes predictions through a Flask REST API.

---

# Objective

The objective of this project is to:

- Forecast future sales for each state
- Handle seasonality and trend
- Handle missing values
- Perform feature engineering
- Compare multiple forecasting models
- Select the best model automatically
- Serve predictions through API

---

# Models Implemented

The following forecasting models were implemented and compared:

1. ARIMA / SARIMA
2. Facebook Prophet
3. XGBoost Regressor
4. LSTM Deep Learning Model

---

# Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Statsmodels
- Prophet
- XGBoost
- TensorFlow / Keras
- Flask

---

# Project Structure

```bash
sales_forecasting_system/
│
├── app.py
├── train.py
├── config.py
├── requirements.txt
├── README.md
│
├── data/
│   └── sales_data.xlsx
│
├── models/
│   ├── metrics/
│   └── saved_models/
│
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── model_selector.py
│   │
│   ├── models/
│   │   ├── arima_model.py
│   │   ├── prophet_model.py
│   │   ├── xgboost_model.py
│   │   └── lstm_model.py
│   │
│   └── utils/
│       └── metrics.py