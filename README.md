# California Housing Price Prediction

This project uses machine learning to predict California housing prices based on demographic and geographic factors.  
It provides a complete end-to-end workflow: data exploration, cleaning, feature engineering, model training, evaluation, and saving.

---

## Project Overview

The goal is to build a regression model that predicts median house values using the California Housing dataset.  
Features include:
- Median income  
- Average rooms and bedrooms  
- Population  
- Latitude and longitude  

Three models were trained and compared:
- Linear Regression  
- Random Forest Regressor  
- XGBoost Regressor  

The XGBoost model achieved the best performance.

---

## Model Performance

| Model | R² Score | RMSE |
|-------|-----------|------|
| XGBoost Regressor | 0.845 | 0.45 |
| Random Forest | 0.805 | 0.51 |
| Linear Regression | 0.668 | 0.66 |

**Best Model:** XGBoost Regressor — highest R² and lowest RMSE.

---

## Key Insights

- Median income has the strongest positive correlation with house prices.  
- Geographic features (latitude and longitude) also influence housing prices.  
- Engineered features such as `RoomsPerHousehold` and `BedroomsPerRoom` improved model performance.

---
## Model Saving

The final model and scaler are saved for reuse:
- `xgboost_model.pkl`
- `scaler.pkl`

Load them in Python to make predictions without retraining:

```python
import joblib
model = joblib.load("xgboost_model.pkl")
scaler = joblib.load("scaler.pkl")

This project demonstrates a complete machine learning workflow for predicting California housing prices.
The XGBoost model achieved the best results, showing that ensemble learning is highly effective for regression tasks on real-world datasets.
