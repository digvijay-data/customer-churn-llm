# What drives churn

## Overall churn rate
The average churn rate in the training data is 27%.

## Contract type
Month-to-month customers churn 43% of the time. One-year contracts churn about 11% and two-year contracts only about 3%. Contract type is the strongest single driver of churn.

## Tenure
New customers churn most: 52% of customers in their first 6 months leave, 37% at 7 to 12 months, 29% at 13 to 24 months, 20% at 25 to 48 months and only 10% after 4 years.

## Payment method
Customers paying by electronic check churn 46% of the time, compared with about 15 to 19% for mailed check, bank transfer and credit card. Automatic payments are linked to much lower churn.

## Internet service
Fiber optic customers churn 42% of the time, DSL customers 19% and customers without internet 7%. Fiber customers pay higher monthly charges, which may explain part of the gap.

## Support and security add-ons
Customers without Tech Support churn 42% of the time and customers without Online Security 42%. Customers with these services churn far less.

## Other signals
Senior citizens churn 41%, customers with paperless billing 34%, customers without a partner 33% and without dependents 31%.

## How the app explains a prediction
The app explains every prediction in two ways. First, the model's own contributions (SHAP values from CatBoost) show which features pushed this customer's risk up or down, for example tenure of 3 months, being a new customer, fiber optic internet and a month-to-month contract. Second, it lists each attribute whose segment churns at least 25% more than the 27% average, for example "Month-to-month: 43% vs 27% average", together with a retention action.
