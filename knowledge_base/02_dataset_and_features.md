# Dataset and features

## Dataset
The project uses the IBM Telco Customer Churn dataset: 7,043 customers, 19 input features and the Churn label. Monetary values are in US dollars. 1,869 customers (26.5%) churned.

## Data cleaning
TotalCharges is stored as text in the raw file and is blank for 11 brand-new customers whose tenure is 0. It is converted to a number and the 11 blanks are filled with the median during preprocessing. customerID is dropped because it carries no signal. Churn Yes/No is mapped to 1/0.

## Demographic features
- gender: Male or Female.
- SeniorCitizen: 1 if the customer is a senior citizen, otherwise 0.
- Partner: whether the customer has a partner (Yes/No).
- Dependents: whether the customer has dependents (Yes/No).

## Account features
- tenure: number of months the customer has been with the company (0 to 72).
- Contract: Month-to-month, One year or Two year.
- PaperlessBilling: Yes/No.
- PaymentMethod: Electronic check, Mailed check, Bank transfer (automatic) or Credit card (automatic).
- MonthlyCharges: the current monthly bill.
- TotalCharges: the total amount billed so far.

## Service features
- PhoneService and MultipleLines (Yes, No, No phone service).
- InternetService: DSL, Fiber optic or No.
- OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies: Yes, No or No internet service.

## Target variable
Churn: 1 if the customer left within the last month, otherwise 0.
