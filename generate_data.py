"""
generate_data.py
────────────────
Generates synthetic customer loyalty data modelled on a Sri Lankan
supermarket programme (think Keells, Cargills, Arpico style).

Churn definition: no purchase in the last 90 days.

Run:
    python generate_data.py
Output:
    data/customers.csv
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random

SEED = 42
np.random.seed(SEED)
random.seed(SEED)

# ── Sri Lanka specific config ─────────────────────────────────────────────────
DISTRICTS = {
    "Colombo":      0.30,   # share of customer base
    "Gampaha":      0.18,
    "Kandy":        0.12,
    "Galle":        0.08,
    "Kurunegala":   0.07,
    "Kalutara":     0.07,
    "Ratnapura":    0.05,
    "Matara":       0.05,
    "Other":        0.08,
}

SEGMENTS = {
    "Premium":   0.15,   # high spend, high frequency
    "Regular":   0.50,   # moderate spend/frequency
    "Occasional":0.25,   # low frequency
    "New":       0.10,   # registered < 6 months
}

CATEGORIES = [
    "Groceries", "Dairy", "Bakery", "Beverages",
    "Personal Care", "Household", "Frozen", "Snacks"
]

TODAY = datetime(2024, 12, 31)
N_CUSTOMERS = 5000


def random_date(start_days_ago, end_days_ago):
    days = random.randint(end_days_ago, start_days_ago)
    return TODAY - timedelta(days=days)


def generate_customer(cust_id):
    # ── Assign segment ──────────────────────────────────────────────
    segment = np.random.choice(
        list(SEGMENTS.keys()),
        p=list(SEGMENTS.values())
    )

    # ── Registration date ───────────────────────────────────────────
    if segment == "New":
        reg_date = random_date(180, 14)
    else:
        reg_date = random_date(1460, 181)   # 6 months – 4 years ago

    tenure_days = (TODAY - reg_date).days

    # ── Segment-based behavioural parameters ─────────────────────────
    if segment == "Premium":
        avg_basket       = np.random.normal(4500, 800)    # LKR
        purchases_per_yr = np.random.normal(48, 8)        # ~weekly
        promo_rate       = np.random.uniform(0.3, 0.7)
        cat_diversity    = np.random.randint(5, 9)
        churn_base_prob  = 0.08

    elif segment == "Regular":
        avg_basket       = np.random.normal(2500, 600)
        purchases_per_yr = np.random.normal(24, 6)        # ~bi-weekly
        promo_rate       = np.random.uniform(0.2, 0.5)
        cat_diversity    = np.random.randint(3, 7)
        churn_base_prob  = 0.20

    elif segment == "Occasional":
        avg_basket       = np.random.normal(1500, 400)
        purchases_per_yr = np.random.normal(8, 4)         # monthly-ish
        promo_rate       = np.random.uniform(0.1, 0.3)
        cat_diversity    = np.random.randint(1, 4)
        churn_base_prob  = 0.45

    else:  # New
        avg_basket       = np.random.normal(2000, 700)
        purchases_per_yr = np.random.normal(6, 3)
        promo_rate       = np.random.uniform(0.1, 0.4)
        cat_diversity    = np.random.randint(1, 5)
        churn_base_prob  = 0.30

    # ── Derived features ─────────────────────────────────────────────
    avg_basket        = max(300, avg_basket)
    purchases_per_yr  = max(1, purchases_per_yr)

    total_purchases   = max(1, int(purchases_per_yr * tenure_days / 365))
    total_spend       = avg_basket * total_purchases

    # Frequency drop: how much has purchase rate declined in last 3 months
    # vs their historical average — key churn signal
    recent_purchases  = max(0, int(np.random.normal(
        purchases_per_yr / 4 * (0.4 if np.random.random() < churn_base_prob else 1.0),
        2
    )))
    expected_recent   = purchases_per_yr / 4
    freq_drop_pct     = max(0, (expected_recent - recent_purchases) / expected_recent * 100)

    # Days since last purchase
    if recent_purchases == 0:
        days_since_last = random.randint(91, 365)
    else:
        days_since_last = random.randint(1, 89)

    # Support contacts — dissatisfied customers contact more before churning
    support_contacts = np.random.poisson(0.5 + (1.5 if churn_base_prob > 0.3 else 0))

    # App engagement score (0–100) — lower = less engaged = churn risk
    app_score = max(0, min(100, np.random.normal(
        30 if churn_base_prob > 0.35 else 65, 20
    )))

    district = np.random.choice(
        list(DISTRICTS.keys()),
        p=list(DISTRICTS.values())
    )

    age = int(np.random.normal(38, 12))
    age = max(18, min(75, age))

    gender = np.random.choice(["F", "M"], p=[0.54, 0.46])

    # ── Churn label ──────────────────────────────────────────────────
    # A customer is churned if no purchase in 90+ days
    # We add noise so the model has something real to learn
    churn_score = (
        (days_since_last > 90) * 1.0
        + (freq_drop_pct > 50) * 0.3
        + (app_score < 30) * 0.2
        + (support_contacts > 2) * 0.15
    )
    churned = int(churn_score >= 1.0 or
                  (churn_score > 0.5 and np.random.random() < 0.4))

    return {
        "customer_id":          f"CUST{cust_id:05d}",
        "age":                  age,
        "gender":               gender,
        "district":             district,
        "segment":              segment,
        "tenure_days":          tenure_days,
        "total_purchases":      total_purchases,
        "total_spend_lkr":      round(total_spend, 2),
        "avg_basket_size_lkr":  round(avg_basket, 2),
        "purchase_freq_annual": round(purchases_per_yr, 1),
        "recent_purchases_90d": recent_purchases,
        "freq_drop_pct":        round(freq_drop_pct, 1),
        "days_since_last_purch":days_since_last,
        "promo_redemption_rate":round(promo_rate, 3),
        "category_diversity":   cat_diversity,
        "app_engagement_score": round(app_score, 1),
        "support_contacts":     int(support_contacts),
        "churned":              churned,
    }


if __name__ == "__main__":
    print("Generating synthetic customer data...")
    records = [generate_customer(i) for i in range(1, N_CUSTOMERS + 1)]
    df = pd.DataFrame(records)

    df.to_csv("data/customers.csv", index=False)

    print(f"\n✓ Generated {len(df):,} customers")
    print(f"  Churn rate      : {df['churned'].mean():.1%}")
    print(f"  Segments        : {df['segment'].value_counts().to_dict()}")
    print(f"  Avg basket (LKR): {df['avg_basket_size_lkr'].mean():,.0f}")
    print(f"\nSaved → data/customers.csv")
