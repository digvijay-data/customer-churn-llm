# Customer Churn Prediction project overview

## What the project does
The Customer Churn Prediction project predicts whether a telecom customer is likely to leave the company (churn) or stay. It gives a churn probability, a Low / Medium / High risk band, revenue at risk, the model's own explanation, the customer's risk drivers and a retention action for each driver. It can also score a whole CSV of customers. It is served as a Flask web app and a JSON API.

## Why churn matters
Customer churn means customers cancelling their service. In the Telco dataset about 1 in 4 customers churn (26.5%). Acquiring a new customer costs much more than keeping an existing one, and retention budgets are limited, so the business needs to know who is likely to leave, why, and what to offer them.

## Business benefits
The model lets a retention team focus calls, discounts and offers on the customers most likely to leave instead of contacting everyone. This reduces churn, protects monthly revenue and improves customer satisfaction.

## Machine learning workflow
1. Data ingestion: read the CSV, fix TotalCharges, encode Churn as 1/0, stratified 80/20 train/test split.
2. Data transformation: a scikit-learn ColumnTransformer with median imputation and standard scaling for numeric columns, and most-frequent imputation and one-hot encoding for categorical columns.
3. Model training: 8 classifiers are tuned with 5-fold cross-validation on the training set.
4. Model selection: the model with the highest cross-validated ROC-AUC (CatBoost) and a tuned decision threshold are saved.
5. Prediction: the Flask app loads the preprocessor and model and scores new customers.

## Technologies used
Python, pandas, NumPy, scikit-learn, CatBoost, LightGBM, XGBoost, Flask, gunicorn, Docker, pytest and GitHub Actions.

## Repository
The code of the prediction project is on GitHub at github.com/digvijay-data/customer-churn-prediction. This assistant (customer-churn-llm) answers questions about it using retrieval-augmented generation.
