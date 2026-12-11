# Telco Customer Churn: Who Will Leave, and Is Saving Them Worth It?

A telecom company is losing customers. I built a model that ranks customers by how likely they are to leave, then used that ranking to forecast customer losses and revenue over the next 12 months and to test whether a retention program would pay for itself.

**Tools:** Python, pandas, scikit-learn, matplotlib · **Data:** IBM Telco Customer Churn sample (7,043 customers)

---

## Key findings

- **The riskiest 20% of customers include about half of everyone who leaves.** Calling customers in model order reaches leavers 2.5 times faster than calling at random.
- **A simple model was good enough.** Logistic regression ranked customers as well as a random forest and a neural network (cross-validated ROC AUC 0.846 vs. 0.848 and 0.842), so I kept the model that's easiest to explain. It scored 0.842 on the held-out test set.
- **Who leaves:** new customers (53% of customers in their first six months left), month-to-month contracts (43%), fiber optic internet (42%) and electronic check payments (45%).
- **If nothing changes, about 11% of current customers (579 of 5,174) are expected to leave within a year**, and monthly revenue from this group falls 11.5%. About 80% of those losses come from the At risk group.
- **A blanket retention program doesn't pay.** Even if it cut At risk churn by 30%, it could only spend about $4 per customer contact per month and still break even within a year. It works as a cheap, narrowly targeted campaign, not as monthly calls to everyone flagged.

<p align="center"><img src="reports/figures/cumulative_gains.png" width="48%"> <img src="reports/figures/retention_breakeven.png" width="48%"></p>

---

## How I approached it

### Part 1 — Predicting who will leave ([notebook](notebooks/01_churn_prediction.ipynb))

1. **Explored** churn rates by contract, tenure, internet service and payment method.
2. **Held back 20% of customers** as a test set and didn't touch it until the end.
3. **Compared five models** with 5-fold cross-validation on the training data: a baseline, logistic regression, a decision tree, a random forest and a neural network (MLP). Preprocessing (scaling and one-hot encoding) sits inside a pipeline, so nothing leaks between folds.
4. **Picked a model with a rule set in advance:** the simplest model within one standard deviation of the best ROC AUC.
5. **Chose a decision threshold (0.32)** using out-of-fold predictions on the training set. At this cut-off the model catches 73% of leavers on the test set, compared with 56% at the default 0.50.
6. **Checked what drives predictions** with permutation importance and odds ratios. Tenure matters most, followed by internet service, contract type and monthly charges.

![Churn rate by customer group](reports/figures/churn_by_segment.png)

### Part 2 — Forecasting losses and testing a retention program ([notebook](notebooks/02_retention_forecast_and_roi.ipynb))

1. **Split customers into Active and At risk** using Part 1's out-of-fold scores.
2. **Estimated a monthly churn rate for each group** as leavers ÷ customer-months of history: 3.7% a month for At risk customers vs. 0.25% for Active ones.
3. **Built a three-state Markov chain** (Active, At risk, Churned) and forecast customers and revenue month by month for a year.
4. **Simulated 1,000 years** customer by customer to see how much the result could move by chance (about ±22 customers).
5. **Tested the assumptions I couldn't measure** (how often customers move between Active and At risk). They change the forecast far more than randomness does, from about 360 to 815 customers lost.
6. **Worked out the break-even cost** of a retention program for a range of possible effects, instead of guessing a single effect.

![12-month forecast](reports/figures/twelve_month_forecast.png)

---

## Recommendations

1. **Use the risk list to target, not to blanket.** Start retention work at the top of the list, where leavers are concentrated, and use low-cost channels such as email or text.
2. **Run a small A/B pilot** on the highest-risk customers before funding a full program. The real effect size is the biggest unknown in the business case.
3. **Re-score customers every month.** That measures how often people move between Active and At risk, which is the biggest assumption in the forecast.
4. **Judge the program on customer lifetime value**, not just one year of revenue. A saved customer usually keeps paying long after the first year.

## Limitations

- The data is a public sample from a fictional company, captured at a single point in time, so I can't test how the model holds up month to month.
- Monthly churn rates assume a constant rate over a customer's life. In reality new customers leave faster.
- Feature importance and odds ratios describe what the model uses, not what causes customers to leave.

---

## Project structure

```
├── data/
│   ├── raw/Telco-Customer-Churn.csv        # original data (see data/README.md)
│   └── processed/customer_risk_scores.csv  # risk score per customer, made by notebook 01
├── notebooks/
│   ├── 01_churn_prediction.ipynb           # Part 1: modelling
│   └── 02_retention_forecast_and_roi.ipynb # Part 2: forecast, simulation, ROI
├── reports/
│   ├── figures/                            # every chart in the notebooks
│   └── model_summary.json                  # chosen model, threshold, test results
├── src/
│   ├── data.py                             # loading and cleaning
│   └── markov.py                           # transition matrix, forecast, simulation
└── requirements.txt
```

## How to run

```bash
git clone https://github.com/FOFOLN6/telco-churn-retention-analytics.git
cd telco-churn-retention-analytics
pip install -r requirements.txt
jupyter notebook notebooks/
```

Run `01_churn_prediction.ipynb` first, since it creates the risk scores that `02_retention_forecast_and_roi.ipynb` uses. Both notebooks already include their outputs, so you can also just read them on GitHub.

**In Google Colab:** run this in the first cell, then open the notebooks from the `notebooks` folder.

```python
!git clone https://github.com/FOFOLN6/telco-churn-retention-analytics.git
%cd telco-churn-retention-analytics/notebooks
```

## Data

IBM Telco Customer Churn sample dataset, from [IBM/telco-customer-churn-on-icp4d](https://github.com/IBM/telco-customer-churn-on-icp4d), licensed under Apache 2.0. Details and cleaning steps are in [`data/README.md`](data/README.md).

## Author

**Fangfang (Liora) Lin** · [LinkedIn](https://www.linkedin.com/in/fangfang99)
