"""
app.py — Customer Churn Prediction Dashboard
─────────────────────────────────────────────
Streamlit app that trains the ML pipeline live and lets
recruiters/stakeholders explore churn predictions interactively.

Run:
    pip install streamlit pandas numpy scikit-learn xgboost plotly
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection   import train_test_split
from sklearn.preprocessing     import StandardScaler, OneHotEncoder
from sklearn.compose           import ColumnTransformer
from sklearn.pipeline          import Pipeline
from sklearn.ensemble          import RandomForestClassifier
from sklearn.metrics           import roc_auc_score, f1_score, confusion_matrix
from xgboost                   import XGBClassifier

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Churn Prediction · Sri Lankan Retail",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #F8FAFC; }
    .metric-card {
        background: white;
        border-radius: 12px;
        padding: 20px 24px;
        box-shadow: 0 1px 4px rgba(0,0,0,0.08);
        border-left: 4px solid #1B3A6B;
    }
    .metric-value { font-size: 2rem; font-weight: 700; color: #1B3A6B; }
    .metric-label { font-size: 0.85rem; color: #6B7280; margin-top: 4px; }
    .risk-high   { color: #DC2626; font-weight: 700; }
    .risk-med    { color: #D97706; font-weight: 700; }
    .risk-low    { color: #16A34A; font-weight: 700; }
    .section-header {
        font-size: 1.1rem; font-weight: 600;
        color: #1B3A6B; margin-bottom: 8px;
        padding-bottom: 6px;
        border-bottom: 2px solid #E5E7EB;
    }
    div[data-testid="stSidebar"] { background-color: #1B3A6B; }
    div[data-testid="stSidebar"] * { color: white !important; }
    div[data-testid="stSidebar"] .stSelectbox label { color: white !important; }
</style>
""", unsafe_allow_html=True)

# ── Data generation (cached) ──────────────────────────────────────────────────
@st.cache_data
def generate_and_train():
    import random
    from datetime import datetime, timedelta

    SEED = 42
    np.random.seed(SEED)
    random.seed(SEED)

    DISTRICTS = {
        "Colombo":0.30,"Gampaha":0.18,"Kandy":0.12,"Galle":0.08,
        "Kurunegala":0.07,"Kalutara":0.07,"Ratnapura":0.05,
        "Matara":0.05,"Other":0.08
    }
    SEGMENTS = {"Premium":0.15,"Regular":0.50,"Occasional":0.25,"New":0.10}
    TODAY    = datetime(2024,12,31)

    def rdate(a,b):
        return TODAY - timedelta(days=random.randint(b,a))

    rows = []
    for i in range(5000):
        seg   = np.random.choice(list(SEGMENTS),p=list(SEGMENTS.values()))
        reg   = rdate(180,14) if seg=="New" else rdate(1460,181)
        ten   = (TODAY-reg).days

        params = {
            "Premium":    dict(basket=4500, freq=48, promo=0.5, cat=7, cp=0.08),
            "Regular":    dict(basket=2500, freq=24, promo=0.35,cat=5, cp=0.20),
            "Occasional": dict(basket=1500, freq=8,  promo=0.2, cat=2, cp=0.45),
            "New":        dict(basket=2000, freq=6,  promo=0.25,cat=3, cp=0.30),
        }[seg]

        basket  = max(300,  np.random.normal(params["basket"],params["basket"]*0.2))
        freq    = max(1,    np.random.normal(params["freq"],   params["freq"]*0.25))
        promo   = np.random.uniform(params["promo"]-0.1, params["promo"]+0.1)
        cat     = np.random.randint(max(1,params["cat"]-2), params["cat"]+1)
        cp      = params["cp"]

        total_p = max(1, int(freq * ten/365))
        rec_p   = max(0, int(np.random.normal(
            freq/4 * (0.3 if np.random.random()<cp else 1.0), 1.5)))
        exp_rec = freq/4
        fd_pct  = max(0,(exp_rec-rec_p)/exp_rec*100)
        dslp    = random.randint(91,365) if rec_p==0 else random.randint(1,89)
        app     = max(0,min(100,np.random.normal(35 if cp>0.35 else 65,18)))
        supp    = np.random.poisson(0.5+(1.5 if cp>0.3 else 0))
        dist    = np.random.choice(list(DISTRICTS),p=list(DISTRICTS.values()))
        age     = int(np.clip(np.random.normal(38,12),18,75))
        gender  = np.random.choice(["F","M"],p=[0.54,0.46])

        cs = (dslp>90)*1.0+(fd_pct>50)*0.3+(app<30)*0.2+(supp>2)*0.15
        ch = int(cs>=1.0 or (cs>0.5 and np.random.random()<0.4))

        rows.append(dict(
            customer_id=f"CUST{i+1:05d}", age=age, gender=gender,
            district=dist, segment=seg, tenure_days=ten,
            total_purchases=total_p,
            total_spend_lkr=round(basket*total_p,2),
            avg_basket_size_lkr=round(basket,2),
            purchase_freq_annual=round(freq,1),
            recent_purchases_90d=rec_p,
            freq_drop_pct=round(fd_pct,1),
            days_since_last_purch=dslp,
            promo_redemption_rate=round(promo,3),
            category_diversity=cat,
            app_engagement_score=round(app,1),
            support_contacts=int(supp),
            churned=ch
        ))

    df = pd.DataFrame(rows)

    # Feature engineering
    df["spend_velocity"]      = df["total_spend_lkr"]/(df["tenure_days"]+1)
    df["recency_risk_score"]  = df["days_since_last_purch"]/365
    df["engagement_drop_idx"] = (df["freq_drop_pct"]/100)*(1-df["app_engagement_score"]/100)
    df["is_high_value"]       = (df["total_spend_lkr"]>df["total_spend_lkr"].quantile(0.80)).astype(int)

    NUM = ["age","tenure_days","total_purchases","avg_basket_size_lkr",
           "purchase_freq_annual","recent_purchases_90d","freq_drop_pct",
           "days_since_last_purch","promo_redemption_rate","category_diversity",
           "app_engagement_score","support_contacts",
           "spend_velocity","recency_risk_score","engagement_drop_idx","is_high_value"]
    CAT = ["gender","district","segment"]

    X = df[NUM+CAT]; y = df["churned"]
    Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)

    prep = ColumnTransformer([
        ("num", StandardScaler(), NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore",sparse_output=False), CAT)
    ])

    model = Pipeline([
        ("prep", prep),
        ("model", RandomForestClassifier(
            n_estimators=200, max_depth=8, random_state=42, class_weight="balanced"))
    ])
    model.fit(Xtr, ytr)

    df["churn_prob"]   = model.predict_proba(X)[:,1]
    df["churn_pred"]   = model.predict(X)
    df["risk_tier"]    = pd.cut(df["churn_prob"],
                                bins=[0,.35,.65,1.0],
                                labels=["Low","Medium","High"])

    auc = roc_auc_score(yte, model.predict_proba(Xte)[:,1])
    f1  = f1_score(yte, model.predict(Xte))

    ohe_cols     = model.named_steps["prep"]\
                       .named_transformers_["cat"]\
                       .get_feature_names_out(CAT).tolist()
    all_features = NUM + ohe_cols
    importances  = model.named_steps["model"].feature_importances_
    feat_df      = pd.DataFrame({"Feature":all_features,"Importance":importances})\
                     .sort_values("Importance",ascending=False).head(10)

    return df, model, auc, f1, feat_df, NUM, CAT

# ── Load ──────────────────────────────────────────────────────────────────────
with st.spinner("Training model on 5,000 customers…"):
    df, model, auc, f1, feat_df, NUM, CAT = generate_and_train()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛒 Churn Dashboard")
    st.markdown("*Sri Lankan Retail Loyalty*")
    st.markdown("---")
    st.markdown("### Filters")

    seg_filter  = st.multiselect("Segment",
        options=df["segment"].unique().tolist(),
        default=df["segment"].unique().tolist())

    dist_filter = st.multiselect("District",
        options=sorted(df["district"].unique().tolist()),
        default=sorted(df["district"].unique().tolist()))

    risk_filter = st.multiselect("Risk Tier",
        options=["High","Medium","Low"],
        default=["High","Medium","Low"])

    st.markdown("---")
    st.markdown("### Model Performance")
    st.metric("ROC-AUC", f"{auc:.4f}")
    st.metric("F1-Score", f"{f1:.4f}")
    st.markdown("---")
    st.caption("Built by Yasuri Lalindya Fernando")
    st.caption("BSc Data Science · UOC")

# ── Apply filters ─────────────────────────────────────────────────────────────
fdf = df[
    df["segment"].isin(seg_filter) &
    df["district"].isin(dist_filter) &
    df["risk_tier"].isin(risk_filter)
]

# ── Title ─────────────────────────────────────────────────────────────────────
st.markdown("# Customer Churn Prediction")
st.markdown("**Sri Lankan Supermarket Loyalty Programme** — Random Forest · 5,000 customers · 4-model iterative pipeline")
st.markdown("---")

# ── KPI row ───────────────────────────────────────────────────────────────────
k1,k2,k3,k4 = st.columns(4)

with k1:
    st.markdown(f"""<div class="metric-card">
        <div class="metric-value">{len(fdf):,}</div>
        <div class="metric-label">Customers in View</div>
    </div>""", unsafe_allow_html=True)

with k2:
    cr = fdf["churned"].mean()*100
    st.markdown(f"""<div class="metric-card">
        <div class="metric-value">{cr:.1f}%</div>
        <div class="metric-label">Churn Rate</div>
    </div>""", unsafe_allow_html=True)

with k3:
    high_risk_n = (fdf["risk_tier"]=="High").sum()
    st.markdown(f"""<div class="metric-card">
        <div class="metric-value risk-high">{high_risk_n:,}</div>
        <div class="metric-label">High-Risk Customers</div>
    </div>""", unsafe_allow_html=True)

with k4:
    rev_at_risk = (fdf[fdf["risk_tier"]=="High"]["avg_basket_size_lkr"] *
                   fdf[fdf["risk_tier"]=="High"]["purchase_freq_annual"]/4).sum()
    st.markdown(f"""<div class="metric-card">
        <div class="metric-value">LKR {rev_at_risk:,.0f}</div>
        <div class="metric-label">Quarterly Revenue at Risk</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Row 2: Churn by segment + Risk distribution ───────────────────────────────
c1, c2 = st.columns([1.2, 1])

with c1:
    st.markdown('<div class="section-header">Churn Rate by Segment</div>', unsafe_allow_html=True)
    seg_data = fdf.groupby("segment").agg(
        Customers=("churned","count"),
        Churned=("churned","sum")
    ).reset_index()
    seg_data["Churn Rate %"] = (seg_data["Churned"]/seg_data["Customers"]*100).round(1)

    fig = px.bar(seg_data, x="segment", y="Churn Rate %",
                 color="Churn Rate %",
                 color_continuous_scale=["#22C55E","#F59E0B","#EF4444"],
                 text="Churn Rate %",
                 labels={"segment":"Segment"},
                 height=300)
    fig.update_traces(texttemplate="%{text}%", textposition="outside")
    fig.update_layout(
        plot_bgcolor="white", paper_bgcolor="white",
        margin=dict(t=20,b=20,l=10,r=10),
        coloraxis_showscale=False,
        font=dict(family="Calibri"),
        xaxis=dict(title=""),
    )
    st.plotly_chart(fig, use_container_width=True)

with c2:
    st.markdown('<div class="section-header">Risk Tier Distribution</div>', unsafe_allow_html=True)
    risk_counts = fdf["risk_tier"].value_counts().reset_index()
    risk_counts.columns = ["Risk","Count"]

    fig2 = px.pie(risk_counts, values="Count", names="Risk",
                  color="Risk",
                  color_discrete_map={"High":"#EF4444","Medium":"#F59E0B","Low":"#22C55E"},
                  hole=0.55, height=300)
    fig2.update_layout(
        plot_bgcolor="white", paper_bgcolor="white",
        margin=dict(t=20,b=20,l=10,r=30),
        legend=dict(orientation="v", x=1),
        font=dict(family="Calibri"),
    )
    fig2.update_traces(textinfo="percent+label")
    st.plotly_chart(fig2, use_container_width=True)

# ── Row 3: Feature importance + District heatmap ──────────────────────────────
c3, c4 = st.columns([1.2, 1])

with c3:
    st.markdown('<div class="section-header">Top 10 Churn Predictors</div>', unsafe_allow_html=True)
    fig3 = px.bar(feat_df.sort_values("Importance"),
                  x="Importance", y="Feature",
                  orientation="h",
                  color="Importance",
                  color_continuous_scale=["#BFDBFE","#1B3A6B"],
                  height=340)
    fig3.update_layout(
        plot_bgcolor="white", paper_bgcolor="white",
        margin=dict(t=10,b=20,l=10,r=10),
        coloraxis_showscale=False,
        font=dict(family="Calibri"),
        yaxis=dict(title=""),
        xaxis=dict(title="Importance Score"),
    )
    st.plotly_chart(fig3, use_container_width=True)

with c4:
    st.markdown('<div class="section-header">Churn Rate by District</div>', unsafe_allow_html=True)
    dist_data = fdf.groupby("district").agg(
        Customers=("churned","count"),
        Churned=("churned","sum")
    ).reset_index()
    dist_data["Churn Rate %"] = (dist_data["Churned"]/dist_data["Customers"]*100).round(1)
    dist_data = dist_data.sort_values("Churn Rate %", ascending=True)

    fig4 = px.bar(dist_data, x="Churn Rate %", y="district",
                  orientation="h",
                  color="Churn Rate %",
                  color_continuous_scale=["#22C55E","#EF4444"],
                  height=340)
    fig4.update_layout(
        plot_bgcolor="white", paper_bgcolor="white",
        margin=dict(t=10,b=20,l=10,r=10),
        coloraxis_showscale=False,
        font=dict(family="Calibri"),
        yaxis=dict(title=""),
        xaxis=dict(title="Churn Rate (%)"),
    )
    st.plotly_chart(fig4, use_container_width=True)

# ── Row 4: Churn probability distribution ─────────────────────────────────────
st.markdown('<div class="section-header">Churn Probability Distribution</div>', unsafe_allow_html=True)

fig5 = px.histogram(fdf, x="churn_prob", color="risk_tier",
                    nbins=50, barmode="overlay",
                    color_discrete_map={"High":"#EF4444","Medium":"#F59E0B","Low":"#22C55E"},
                    opacity=0.75,
                    labels={"churn_prob":"Churn Probability","risk_tier":"Risk Tier"},
                    height=260)
fig5.update_layout(
    plot_bgcolor="white", paper_bgcolor="white",
    margin=dict(t=10,b=20,l=10,r=10),
    font=dict(family="Calibri"),
    legend=dict(orientation="h", y=1.1),
)
st.plotly_chart(fig5, use_container_width=True)

# ── Row 5: Live predictor ─────────────────────────────────────────────────────
st.markdown("---")
st.markdown("## 🔮 Live Churn Risk Predictor")
st.markdown("Enter a customer's profile to get an instant churn probability.")

pc1, pc2, pc3 = st.columns(3)

with pc1:
    st.markdown("**Demographics**")
    p_age     = st.slider("Age", 18, 75, 35)
    p_gender  = st.selectbox("Gender", ["F","M"])
    p_district= st.selectbox("District", sorted(df["district"].unique()))
    p_segment = st.selectbox("Segment", ["Premium","Regular","Occasional","New"])

with pc2:
    st.markdown("**Purchase Behaviour**")
    p_tenure  = st.slider("Tenure (days)", 14, 1460, 365)
    p_basket  = st.slider("Avg Basket (LKR)", 300, 8000, 2500)
    p_freq    = st.slider("Annual Purchase Frequency", 1, 80, 24)
    p_rec90   = st.slider("Purchases in Last 90 Days", 0, 20, 5)

with pc3:
    st.markdown("**Engagement**")
    p_dslp    = st.slider("Days Since Last Purchase", 1, 365, 30)
    p_app     = st.slider("App Engagement Score (0–100)", 0, 100, 60)
    p_promo   = st.slider("Promo Redemption Rate", 0.0, 1.0, 0.3)
    p_cat     = st.slider("Category Diversity", 1, 8, 4)
    p_supp    = st.slider("Support Contacts", 0, 10, 1)

if st.button("Predict Churn Risk →", type="primary"):
    exp_rec   = p_freq / 4
    fd_pct    = max(0, (exp_rec - p_rec90) / exp_rec * 100) if exp_rec > 0 else 0
    tot_purch = max(1, int(p_freq * p_tenure / 365))
    tot_spend = p_basket * tot_purch
    sv        = tot_spend / (p_tenure + 1)
    rrs       = p_dslp / 365
    edi       = (fd_pct / 100) * (1 - p_app / 100)
    ihv       = int(tot_spend > df["total_spend_lkr"].quantile(0.80))

    input_df = pd.DataFrame([{
        "age":p_age,"tenure_days":p_tenure,"total_purchases":tot_purch,
        "avg_basket_size_lkr":p_basket,"purchase_freq_annual":p_freq,
        "recent_purchases_90d":p_rec90,"freq_drop_pct":fd_pct,
        "days_since_last_purch":p_dslp,"promo_redemption_rate":p_promo,
        "category_diversity":p_cat,"app_engagement_score":p_app,
        "support_contacts":p_supp,"spend_velocity":sv,
        "recency_risk_score":rrs,"engagement_drop_idx":edi,
        "is_high_value":ihv,"gender":p_gender,
        "district":p_district,"segment":p_segment
    }])

    prob  = model.predict_proba(input_df)[0][1]
    tier  = "🔴 HIGH RISK" if prob>0.65 else ("🟡 MEDIUM RISK" if prob>0.35 else "🟢 LOW RISK")
    color = "#EF4444" if prob>0.65 else ("#F59E0B" if prob>0.35 else "#16A34A")

    r1, r2 = st.columns([1,2])
    with r1:
        st.markdown(f"""
        <div style="background:white;border-radius:12px;padding:28px;
                    text-align:center;border-left:6px solid {color};
                    box-shadow:0 2px 8px rgba(0,0,0,0.1)">
            <div style="font-size:2.8rem;font-weight:800;color:{color}">{prob:.1%}</div>
            <div style="font-size:1.1rem;font-weight:600;margin-top:8px">{tier}</div>
            <div style="font-size:0.8rem;color:#6B7280;margin-top:6px">Churn Probability</div>
        </div>""", unsafe_allow_html=True)

    with r2:
        gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob*100,
            number={"suffix":"%","font":{"size":28}},
            gauge={
                "axis":{"range":[0,100],"tickwidth":1},
                "bar":{"color":color},
                "steps":[
                    {"range":[0,35],"color":"#DCFCE7"},
                    {"range":[35,65],"color":"#FEF9C3"},
                    {"range":[65,100],"color":"#FEE2E2"}
                ],
                "threshold":{"line":{"color":"#1B3A6B","width":3},"value":prob*100}
            }
        ))
        gauge.update_layout(height=220, margin=dict(t=20,b=10,l=30,r=30),
                            font=dict(family="Calibri"))
        st.plotly_chart(gauge, use_container_width=True)

    action = ("⚡ Trigger immediate win-back campaign — personalised discount + app push"
              if prob > 0.65 else
              "📊 Flag for proactive outreach in next 30 days"
              if prob > 0.35 else
              "✅ No action needed — monitor quarterly")
    st.info(f"**Recommended action:** {action}")

# ── Footer: High-risk table ────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### High-Risk Customer List")

high_risk_df = fdf[fdf["risk_tier"]=="High"][[
    "customer_id","segment","district","days_since_last_purch",
    "avg_basket_size_lkr","freq_drop_pct","app_engagement_score","churn_prob"
]].sort_values("churn_prob", ascending=False).head(20)

high_risk_df.columns = [
    "Customer ID","Segment","District","Days Since Purchase",
    "Avg Basket (LKR)","Freq Drop %","App Score","Churn Probability"
]
high_risk_df["Churn Probability"] = high_risk_df["Churn Probability"].apply(lambda x: f"{x:.1%}")

st.dataframe(high_risk_df, use_container_width=True, hide_index=True)
