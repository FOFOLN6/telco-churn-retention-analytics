# Data

## `raw/Telco-Customer-Churn.csv`

The IBM Telco Customer Churn sample dataset: 7,043 customers of a fictional telecom company, with 21 columns covering demographics, services, account details and whether the customer left (`Churn`).

- **Source:** [IBM/telco-customer-churn-on-icp4d](https://github.com/IBM/telco-customer-churn-on-icp4d) on GitHub (`data/Telco-Customer-Churn.csv`)
- **License:** Apache License 2.0, per that repository. The file is included here unchanged.

Cleaning is done in code (`src/data.py`), not in the file:

- `TotalCharges` is stored as text, and 11 customers with `tenure = 0` have a blank value. They haven't been billed yet, so the blank becomes 0.
- `SeniorCitizen` is changed from 0/1 to No/Yes so it's treated like the other yes/no columns.
- `Churn` is changed from Yes/No to 1/0.

## `processed/customer_risk_scores.csv`

Created by `notebooks/01_churn_prediction.ipynb`. One row per customer with an out-of-fold churn risk score and an Active / At risk label. `notebooks/02_retention_forecast_and_roi.ipynb` reads it.
