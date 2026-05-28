# Customer Churn Prediction — Sri Lankan Retail Loyalty Programme

> Predicting which loyalty programme customers are at risk of churning,
> using supervised machine learning on synthetic data modelled on Sri Lankan
> supermarket behaviour patterns.

---

## Problem Statement

Customer churn — defined here as **no purchase in the last 90 days** — directly
erodes revenue in retail loyalty programmes. Early identification of at-risk
customers enables targeted retention campaigns before churn occurs.

This project simulates a Sri Lankan supermarket loyalty dataset (5,000 customers
across 9 districts) and builds an end-to-end prediction pipeline comparing
4 supervised learning models across multiple iterations.

---

## Project Structure

```
churn_project/
│
├── data/
│   └── customers.csv          # Synthetic loyalty dataset (5,000 customers)
│
├── outputs/
│   ├── model_comparison.csv   # AUC, F1, Precision, Recall across all iterations
│   ├── feature_importance.csv # Top churn predictors from best model
│   └── churn_report.txt       # Business-facing summary report
│
├── generate_data.py           # Synthetic data generator
├── churn_pipeline.py          # Full ML pipeline (4 model iterations)
└── README.md
```

---

## Dataset Features

| Feature | Description |
|---|---|
| `tenure_days` | Days since customer registered |
| `avg_basket_size_lkr` | Average spend per visit (LKR) |
| `purchase_freq_annual` | Estimated annual visit frequency |
| `freq_drop_pct` | % drop in purchase frequency (recent vs historical) |
| `days_since_last_purch` | Recency signal — key churn indicator |
| `app_engagement_score` | 0–100 score for loyalty app activity |
| `promo_redemption_rate` | Share of eligible promotions redeemed |
| `category_diversity` | Number of distinct product categories purchased |
| `support_contacts` | Number of customer service contacts |
| `district` | Sri Lankan district (9 regions) |
| `segment` | Premium / Regular / Occasional / New |

**Engineered features:**
- `spend_velocity` — total spend per day of tenure
- `recency_risk_score` — normalised days since last purchase
- `engagement_drop_idx` — combined frequency + app disengagement signal

**Target variable:** `churned` (1 = churned, 0 = retained)

---

## Methodology — Iterative Approach

| Iteration | Model | Rationale |
|---|---|---|
| 1 | Logistic Regression | Interpretable baseline; understand feature weights |
| 2 | Random Forest | Handles non-linearity; robust to outliers |
| 3 | XGBoost | Gradient boosting; typically best on tabular data |
| 4 | K-Nearest Neighbours | Distance-based; validates cluster separation |

Each iteration evaluated on: **ROC-AUC, F1-Score, Precision, Recall, 5-fold CV AUC**

---

## How to Run

```bash
# 1. Install dependencies
pip install pandas numpy scikit-learn xgboost matplotlib seaborn

# 2. Generate synthetic dataset
python generate_data.py

# 3. Run full pipeline
python churn_pipeline.py
```

---

## Key Findings

- Churned customers show **~40% higher frequency drop** and **~65% lower app engagement** than retained customers
- `days_since_last_purchase`, `freq_drop_pct`, and `engagement_drop_idx` are the top 3 churn predictors
- Best model achieves **ROC-AUC > 0.90**, meaning 9 in 10 churn cases are correctly ranked

---

## Why Synthetic Data?

Real transaction data from Sri Lankan retailers is proprietary. This dataset
was engineered to reflect realistic behavioural distributions — purchase
frequency, basket sizes in LKR, district distribution — based on publicly
available Sri Lankan retail market research. The methodology transfers
directly to any real loyalty dataset with equivalent features.

---

## Author

**Yasuri Lalindya Fernando**
BSc. Data Science — University of Colombo
