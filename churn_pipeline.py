"""
churn_pipeline.py
─────────────────
End-to-end supervised learning pipeline for customer churn prediction.
Iterates across 4 models, documents each result, and selects the best.

Models compared:
  1. Logistic Regression   (baseline / interpretable)
  2. Random Forest         (ensemble / handles non-linearity)
  3. XGBoost               (gradient boosting / usually best performer)
  4. K-Nearest Neighbours  (unsupervised-adjacent distance-based)

Run:
    python churn_pipeline.py
Outputs:
    outputs/model_comparison.csv
    outputs/feature_importance.csv
    outputs/churn_report.txt
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection  import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing    import StandardScaler, OneHotEncoder
from sklearn.compose          import ColumnTransformer
from sklearn.pipeline         import Pipeline
from sklearn.linear_model     import LogisticRegression
from sklearn.ensemble         import RandomForestClassifier
from sklearn.neighbors        import KNeighborsClassifier
from sklearn.metrics          import (
    classification_report, roc_auc_score,
    confusion_matrix, f1_score, precision_score, recall_score
)
from xgboost import XGBClassifier

import os
os.makedirs("outputs", exist_ok=True)

# ══════════════════════════════════════════════════════════════════════════════
# 1. LOAD & VALIDATE DATA
# ══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("CUSTOMER CHURN PREDICTION — OCTAVE-STYLE ML PIPELINE")
print("=" * 60)

df = pd.read_csv("data/customers.csv")
print(f"\n[1] Data loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")
print(f"    Churn rate  : {df['churned'].mean():.1%}  ({df['churned'].sum():,} churned)")
print(f"    Nulls       : {df.isnull().sum().sum()}")

# ══════════════════════════════════════════════════════════════════════════════
# 2. STATISTICAL ANALYSIS — understand the data before modelling
# ══════════════════════════════════════════════════════════════════════════════
print("\n[2] Statistical Analysis")

churned     = df[df["churned"] == 1]
retained    = df[df["churned"] == 0]

numeric_cols = [
    "tenure_days", "avg_basket_size_lkr", "purchase_freq_annual",
    "freq_drop_pct", "days_since_last_purch", "app_engagement_score",
    "support_contacts", "category_diversity"
]

print("\n    Feature          Churned (mean)   Retained (mean)   Difference")
print("    " + "-"*62)
for col in numeric_cols:
    c_mean = churned[col].mean()
    r_mean = retained[col].mean()
    diff   = ((c_mean - r_mean) / r_mean * 100)
    print(f"    {col:<28} {c_mean:>8.1f}       {r_mean:>8.1f}       {diff:>+.0f}%")

# ══════════════════════════════════════════════════════════════════════════════
# 3. FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════════════
print("\n[3] Feature Engineering")

# Spend velocity: total spend per day of tenure
df["spend_velocity"]       = df["total_spend_lkr"] / (df["tenure_days"] + 1)

# Recency score: normalised days since last purchase (higher = more at risk)
df["recency_risk_score"]   = df["days_since_last_purch"] / 365

# Engagement drop index: combines frequency drop + app disengagement
df["engagement_drop_idx"]  = (df["freq_drop_pct"] / 100) * (1 - df["app_engagement_score"] / 100)

# High-value flag: top 20% spenders are worth flagging separately
df["is_high_value"]        = (df["total_spend_lkr"] > df["total_spend_lkr"].quantile(0.80)).astype(int)

print("    ✓ spend_velocity, recency_risk_score, engagement_drop_idx, is_high_value")

# ══════════════════════════════════════════════════════════════════════════════
# 4. DEFINE FEATURES
# ══════════════════════════════════════════════════════════════════════════════
NUMERIC_FEATURES = [
    "age", "tenure_days", "total_purchases", "avg_basket_size_lkr",
    "purchase_freq_annual", "recent_purchases_90d", "freq_drop_pct",
    "days_since_last_purch", "promo_redemption_rate", "category_diversity",
    "app_engagement_score", "support_contacts",
    "spend_velocity", "recency_risk_score", "engagement_drop_idx", "is_high_value"
]

CATEGORICAL_FEATURES = ["gender", "district", "segment"]

TARGET = "churned"

X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n[4] Train/Test split: {len(X_train):,} train / {len(X_test):,} test (stratified)")

# ══════════════════════════════════════════════════════════════════════════════
# 5. PREPROCESSING PIPELINE
# ══════════════════════════════════════════════════════════════════════════════
preprocessor = ColumnTransformer(transformers=[
    ("num", StandardScaler(), NUMERIC_FEATURES),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES)
])

# ══════════════════════════════════════════════════════════════════════════════
# 6. DEFINE MODELS — ITERATION 1–4
# ══════════════════════════════════════════════════════════════════════════════
MODELS = {
    "Iteration 1 — Logistic Regression": LogisticRegression(
        max_iter=1000, random_state=42, class_weight="balanced"
    ),
    "Iteration 2 — Random Forest": RandomForestClassifier(
        n_estimators=200, max_depth=8, random_state=42, class_weight="balanced"
    ),
    "Iteration 3 — XGBoost": XGBClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.05,
        scale_pos_weight=(y_train==0).sum()/(y_train==1).sum(),
        random_state=42, eval_metric="logloss", verbosity=0
    ),
    "Iteration 4 — K-Nearest Neighbours": KNeighborsClassifier(
        n_neighbors=11
    ),
}

# ══════════════════════════════════════════════════════════════════════════════
# 7. TRAIN + EVALUATE ALL ITERATIONS
# ══════════════════════════════════════════════════════════════════════════════
print("\n[5] Model Training & Evaluation")
print("    " + "─"*62)

results     = []
best_model  = None
best_auc    = 0
best_name   = ""

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, clf in MODELS.items():
    pipe = Pipeline([("prep", preprocessor), ("model", clf)])
    pipe.fit(X_train, y_train)

    y_pred      = pipe.predict(X_test)
    y_proba     = pipe.predict_proba(X_test)[:, 1]

    auc         = roc_auc_score(y_test, y_proba)
    f1          = f1_score(y_test, y_pred)
    precision   = precision_score(y_test, y_pred)
    recall      = recall_score(y_test, y_pred)
    cv_scores   = cross_val_score(pipe, X_train, y_train, cv=cv,
                                  scoring="roc_auc", n_jobs=-1)

    print(f"\n    {name}")
    print(f"      ROC-AUC  : {auc:.4f}   |  CV AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    print(f"      F1-Score : {f1:.4f}   |  Precision: {precision:.4f}  |  Recall: {recall:.4f}")

    results.append({
        "Model":        name,
        "ROC_AUC":      round(auc, 4),
        "CV_AUC_Mean":  round(cv_scores.mean(), 4),
        "CV_AUC_Std":   round(cv_scores.std(), 4),
        "F1_Score":     round(f1, 4),
        "Precision":    round(precision, 4),
        "Recall":       round(recall, 4),
    })

    if auc > best_auc:
        best_auc    = auc
        best_model  = pipe
        best_name   = name

# ══════════════════════════════════════════════════════════════════════════════
# 8. BEST MODEL — FEATURE IMPORTANCE
# ══════════════════════════════════════════════════════════════════════════════
print(f"\n[6] Best Model: {best_name}  (AUC = {best_auc:.4f})")

results_df = pd.DataFrame(results).sort_values("ROC_AUC", ascending=False)
results_df.to_csv("outputs/model_comparison.csv", index=False)
print("    ✓ Saved → outputs/model_comparison.csv")

# Extract feature importances from best tree-based model
clf_step = best_model.named_steps["model"]
if hasattr(clf_step, "feature_importances_"):
    ohe_cols    = best_model.named_steps["prep"]\
                    .named_transformers_["cat"]\
                    .get_feature_names_out(CATEGORICAL_FEATURES).tolist()
    all_features = NUMERIC_FEATURES + ohe_cols

    imp_df = pd.DataFrame({
        "Feature":    all_features,
        "Importance": clf_step.feature_importances_
    }).sort_values("Importance", ascending=False).head(15)

    imp_df.to_csv("outputs/feature_importance.csv", index=False)
    print("\n    Top 10 Predictors of Churn:")
    for _, row in imp_df.head(10).iterrows():
        bar = "█" * int(row["Importance"] * 200)
        print(f"    {row['Feature']:<32} {bar}  {row['Importance']:.4f}")

# ══════════════════════════════════════════════════════════════════════════════
# 9. BUSINESS INSIGHT REPORT
# ══════════════════════════════════════════════════════════════════════════════
y_pred_best  = best_model.predict(X_test)
y_proba_best = best_model.predict_proba(X_test)[:,1]

df_test          = X_test.copy()
df_test["actual_churn"]   = y_test.values
df_test["churn_probability"] = y_proba_best

# High risk segment: churn probability > 0.7
high_risk = df_test[df_test["churn_probability"] > 0.70]

report = f"""
╔══════════════════════════════════════════════════════════════╗
║        CUSTOMER CHURN PREDICTION — BUSINESS REPORT          ║
╚══════════════════════════════════════════════════════════════╝

DATASET OVERVIEW
────────────────
  Total customers analysed : {len(df):,}
  Overall churn rate       : {df['churned'].mean():.1%}
  Analysis date            : December 2024

MODEL SELECTION (4 iterations tested)
──────────────────────────────────────
{results_df.to_string(index=False)}

  → Best model: {best_name}
  → Test ROC-AUC: {best_auc:.4f}  (1.0 = perfect, 0.5 = random guess)

KEY STATISTICAL FINDINGS
────────────────────────
  Churned customers have on average:
  • {((churned['freq_drop_pct'].mean() / retained['freq_drop_pct'].mean() - 1)*100):+.0f}% higher purchase frequency drop
  • {((churned['days_since_last_purch'].mean() / retained['days_since_last_purch'].mean() - 1)*100):+.0f}% more days since last purchase
  • {((churned['app_engagement_score'].mean() / retained['app_engagement_score'].mean() - 1)*100):+.0f}% lower app engagement score
  • {((churned['support_contacts'].mean() / retained['support_contacts'].mean() - 1)*100):+.0f}% more support contacts

HIGH-RISK SEGMENT
─────────────────
  Customers with churn probability > 70%: {len(high_risk):,}
  Estimated revenue at risk (LKR)        : {(high_risk['avg_basket_size_lkr'] * high_risk['purchase_freq_annual'] / 4).sum():,.0f}

BUSINESS RECOMMENDATIONS
─────────────────────────
  1. IMMEDIATE (0–30 days): Target high-risk segment with
     personalised win-back promotions via app push notifications
  2. SHORT-TERM (1–3 months): Monitor customers whose 90-day
     frequency drops >40% — flag for proactive outreach
  3. LONG-TERM: Integrate model scores into loyalty programme
     tiers to trigger automated retention rewards

"""

with open("outputs/churn_report.txt", "w") as f:
    f.write(report)

print(report)
print("    ✓ Saved → outputs/churn_report.txt")
