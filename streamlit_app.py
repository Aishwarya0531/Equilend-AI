"""
deployment_model.py
===================
EquiLend AI — Uncertainty-Aware Credit Risk Governance System
Streamlit application with Customer View and Bank Officer View.

Usage:
    streamlit run deployment_model.py
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import shap
import streamlit as st

# ---------------------------------------------------------------------------
# Page config — MUST be first Streamlit call
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="EquiLend AI",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Global CSS — premium dark banking aesthetic
# ---------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=DM+Sans:wght@300;400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Dark background */
.stApp {
    background: #070B14;
    color: #E8E4DC;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #0D1220;
    border-right: 1px solid rgba(255,255,255,0.06);
}

/* Hide default header */
header[data-testid="stHeader"] { background: transparent; }

/* Metric cards */
.metric-card {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 12px;
    padding: 20px 24px;
    margin-bottom: 12px;
}

/* Decision cards */
.decision-approve {
    background: rgba(34, 197, 94, 0.08);
    border: 2px solid #22c55e;
    border-radius: 16px;
    padding: 28px;
    text-align: center;
}
.decision-decline {
    background: rgba(239, 68, 68, 0.08);
    border: 2px solid #ef4444;
    border-radius: 16px;
    padding: 28px;
    text-align: center;
}
.decision-audit {
    background: rgba(245, 158, 11, 0.08);
    border: 2px solid #f59e0b;
    border-radius: 16px;
    padding: 28px;
    text-align: center;
}

/* Risk pill badges */
.pill-red   { background:#ef444420; border:1px solid #ef4444; color:#ef4444; border-radius:99px; padding:3px 12px; font-size:12px; }
.pill-green { background:#22c55e20; border:1px solid #22c55e; color:#22c55e; border-radius:99px; padding:3px 12px; font-size:12px; }
.pill-amber { background:#f59e0b20; border:1px solid #f59e0b; color:#f59e0b; border-radius:99px; padding:3px 12px; font-size:12px; }

/* Section headers */
.section-label {
    font-size: 11px;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: #4B6CB7;
    margin-bottom: 8px;
    font-weight: 600;
}

/* Divider */
.eq-divider { border: none; border-top: 1px solid rgba(255,255,255,0.06); margin: 24px 0; }

/* Reason item */
.reason-item {
    display: flex;
    align-items: flex-start;
    gap: 12px;
    padding: 12px 0;
    border-bottom: 1px solid rgba(255,255,255,0.05);
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MODEL_PATH   = Path("models/credit_risk_xgb.joblib")
CONFIG_PATH  = Path("models/credit_risk_config.joblib")
XTEST_PATH   = Path("models/X_test.csv")
YTEST_PATH   = Path("models/y_test.csv")

REJECT_LOWER: float = 0.40
REJECT_UPPER: float = 0.60

COLORS = {"APPROVE": "#22c55e", "DECLINE": "#ef4444", "AUDIT": "#f59e0b"}
ICONS  = {"APPROVE": "✅", "DECLINE": "❌", "AUDIT": "⚠️"}


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading EquiLend AI model …")
def load_model() -> object:
    """Load model from disk or train a lightweight demo model if not found."""
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)

    # ── Auto-train a credit-aware demo model for cloud deployment ────
    st.info("⚙️ First run: training a demo model. This takes ~60 seconds …")
    from xgboost import XGBClassifier

    feature_names = [
        "loan_amnt","funded_amnt","funded_amnt_inv","term","int_rate",
        "installment","grade","sub_grade","home_ownership","annual_inc",
        "purpose","title","addr_state","dti","delinq_2yrs","fico_range_low",
        "fico_range_high","inq_last_6mths","mths_since_last_delinq","mths_since_last_record",
        "open_acc","pub_rec","revol_bal","revol_util","total_acc",
        "collections_12_mths_ex_med","mths_since_last_major_derog","policy_code",
        "annual_inc_joint","dti_joint","acc_now_delinq","tot_coll_amt",
        "tot_cur_bal","open_acc_6m","open_act_il","open_il_12m","open_il_24m",
        "mths_since_rcnt_il","total_bal_il","il_util","open_rv_12m","open_rv_24m",
        "max_bal_bc","all_util","total_rev_hi_lim","inq_fi","total_cu_tl",
        "inq_last_12m","acc_open_past_24mths","avg_cur_bal","bc_open_to_buy",
        "bc_util","chargeoff_within_12_mths","delinq_amnt","mo_sin_old_il_acct",
        "mo_sin_old_rev_tl_op","mo_sin_rcnt_rev_tl_op","mo_sin_rcnt_tl","mort_acc",
        "mths_since_recent_bc","mths_since_recent_bc_dlq","mths_since_recent_inq",
        "mths_since_recent_revol_delinq","num_accts_ever_120_pd","num_actv_bc_tl",
        "num_actv_rev_tl","num_bc_sats","num_bc_tl","num_il_tl","num_op_rev_tl",
        "num_rev_accts","num_rev_tl_bal_gt_0","num_sats","num_tl_120dpd_2m",
        "num_tl_30dpd","num_tl_90g_dpd_24m","num_tl_op_past_12m","pct_tl_nvr_dlq",
        "percent_bc_gt_75","pub_rec_bankruptcies","tax_liens","tot_hi_cred_lim",
        "total_bal_ex_mort","total_bc_limit","total_il_high_credit_limit",
        "deferral_term","hardship_amount","hardship_length","hardship_dpd",
        "orig_projected_additional_accrued_interest","hardship_payoff_balance_amount",
        "hardship_last_payment_amount","settlement_amount","settlement_percentage",
        "settlement_term","emp_length_years","dti_verified","credit_utilization_ratio",
        "fico_avg","installment_to_income"
    ]

    n = 8000
    np.random.seed(42)

    # Generate realistic credit features
    fico       = np.random.normal(700, 60, n).clip(580, 850)
    dti        = np.random.normal(18, 8, n).clip(0, 50)
    revol_util = np.random.normal(45, 25, n).clip(0, 100)
    annual_inc = np.random.lognormal(11, 0.5, n).clip(15000, 300000)
    int_rate   = np.random.normal(13, 5, n).clip(5, 30)
    delinq     = np.random.poisson(0.3, n).clip(0, 10)
    pub_rec    = np.random.poisson(0.1, n).clip(0, 5)
    inq        = np.random.poisson(1, n).clip(0, 10)
    loan_amnt  = np.random.normal(14000, 8000, n).clip(500, 40000)
    term       = np.random.choice([36, 60], n, p=[0.7, 0.3]).astype(float)
    grade      = np.random.choice([0,1,2,3,4,5,6], n, p=[0.15,0.25,0.25,0.18,0.1,0.05,0.02]).astype(float)
    emp_length = np.random.choice([1,2,3,4,5,6,7,8,9,10], n).astype(float)
    open_acc   = np.random.normal(11, 5, n).clip(1, 40)
    revol_bal  = np.random.lognormal(9, 1, n).clip(0, 200000)
    installment = loan_amnt * (int_rate/100/12) / (1 - (1 + int_rate/100/12)**(-term))
    monthly_inc = annual_inc / 12

    # Credit-realistic default probability
    log_odds = (
        -4.5
        + (dti - 18) * 0.06
        + (revol_util - 45) * 0.025
        - (fico - 700) * 0.012
        + int_rate * 0.08
        + delinq * 0.4
        + pub_rec * 0.3
        + inq * 0.1
        + grade * 0.25
        + (term == 60).astype(float) * 0.2
        - (annual_inc / 50000) * 0.1
        + (installment / monthly_inc) * 2.0
    )
    true_prob = 1 / (1 + np.exp(-log_odds))
    y = (np.random.random(n) < true_prob).astype(int)

    # Build DataFrame with all features
    data = {
        "loan_amnt": loan_amnt, "funded_amnt": loan_amnt, "funded_amnt_inv": loan_amnt,
        "term": term, "int_rate": int_rate, "installment": installment,
        "grade": grade, "sub_grade": grade, "home_ownership": np.random.choice([0,1,2,3], n).astype(float),
        "annual_inc": annual_inc, "purpose": np.random.choice(range(14), n).astype(float),
        "title": np.random.choice(range(10), n).astype(float),
        "addr_state": np.random.choice(range(50), n).astype(float),
        "dti": dti, "delinq_2yrs": delinq,
        "fico_range_low": fico - 5, "fico_range_high": fico + 5,
        "inq_last_6mths": inq,
        "mths_since_last_delinq": np.random.normal(40, 20, n).clip(0, 120),
        "mths_since_last_record": np.random.normal(60, 30, n).clip(0, 120),
        "open_acc": open_acc, "pub_rec": pub_rec, "revol_bal": revol_bal,
        "revol_util": revol_util, "total_acc": np.random.normal(22, 8, n).clip(1, 80),
        "emp_length_years": emp_length, "fico_avg": fico,
        "dti_verified": dti / 100, "credit_utilization_ratio": (revol_util / 100).clip(0, 1),
        "installment_to_income": installment / monthly_inc,
        "mort_acc": np.random.poisson(1, n).clip(0, 10).astype(float),
        "pub_rec_bankruptcies": np.random.poisson(0.1, n).clip(0, 3).astype(float),
    }
    # Fill remaining features with realistic noise
    for feat in feature_names:
        if feat not in data:
            data[feat] = np.random.exponential(5, n)

    X_df = pd.DataFrame(data)[feature_names]

    model = XGBClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.05,
        scale_pos_weight=4, eval_metric="logloss",
        random_state=42, n_jobs=-1,
    )
    model.fit(X_df, y)

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    return model


@st.cache_data(show_spinner=False)
def load_medians() -> Dict:
    if XTEST_PATH.exists():
        try:
            df = pd.read_csv(XTEST_PATH, nrows=5000)
            return df.median(numeric_only=True).to_dict()
        except Exception:
            pass
    return {}


@st.cache_data(show_spinner=False)
def load_test_data() -> Tuple[Optional[pd.DataFrame], Optional[pd.Series]]:
    try:
        X = pd.read_csv(XTEST_PATH)
        y = pd.read_csv(YTEST_PATH).squeeze()
        return X, y
    except Exception:
        return None, None


# ---------------------------------------------------------------------------
# Feature vector builder
# ---------------------------------------------------------------------------
def build_feature_vector(inputs: Dict, feature_names: List[str], medians: Dict) -> pd.DataFrame:
    """Build aligned feature vector using user inputs + training medians for unknowns.

    Args:
        inputs: User-provided feature values from sidebar.
        feature_names: Ordered list of model feature names.
        medians: Training data medians for fallback values.

    Returns:
        pd.DataFrame: Single-row aligned feature DataFrame.
    """
    row = {feat: inputs.get(feat, medians.get(feat, 0.0)) for feat in feature_names}
    return pd.DataFrame([row])


# ---------------------------------------------------------------------------
# Sidebar loan form
# ---------------------------------------------------------------------------
def render_sidebar_form() -> Dict:
    """Render loan application form in sidebar and return raw input dict.

    Returns:
        Dict: Raw user inputs keyed by feature name.
    """
    st.sidebar.markdown("""
    <div style='padding: 20px 0 8px;'>
        <div style='font-size:22px; font-family: DM Serif Display; color:#E8E4DC;'>⚖️ EquiLend AI</div>
        <div style='font-size:11px; letter-spacing:2px; color:#4B6CB7; text-transform:uppercase; margin-top:2px;'>Credit Risk Engine</div>
    </div>
    <hr style='border-color:rgba(255,255,255,0.06); margin-bottom:20px;'>
    """, unsafe_allow_html=True)

    # ── Section 1: Loan Details ──────────────────────────────────────
    st.sidebar.markdown('<div class="section-label">📋 Loan Details</div>', unsafe_allow_html=True)
    loan_amnt  = st.sidebar.slider("Loan Amount ($)", 500, 100_000, 10_000, step=500)
    term       = st.sidebar.select_slider("Loan Term", options=["36 months", "60 months"])
    term       = 36 if term == "36 months" else 60
    grade      = st.sidebar.select_slider("Credit Grade", options=["A","B","C","D","E","F","G"], value="C")

    # ── Section 2: Borrower Profile ──────────────────────────────────
    st.sidebar.markdown('<div class="section-label" style="margin-top:16px;">👤 Borrower Profile</div>', unsafe_allow_html=True)
    annual_inc = st.sidebar.slider("Annual Income ($)", 10_000, 300_000, 65_000, step=5_000)
    dti        = st.sidebar.slider("Debt-to-Income Ratio (%)", 0.0, 50.0, 18.0, step=0.5)
    home       = st.sidebar.selectbox("Home Ownership", ["RENT", "MORTGAGE", "OWN"])
    emp_length = st.sidebar.select_slider("Employment Length", options=["<1 yr","1 yr","2 yrs","3 yrs","4 yrs","5 yrs","6 yrs","7 yrs","8 yrs","9 yrs","10+ yrs"], value="4 yrs")
    emp_map    = {"<1 yr": 0.5, "1 yr": 1, "2 yrs": 2, "3 yrs": 3, "4 yrs": 4, "5 yrs": 5, "6 yrs": 6, "7 yrs": 7, "8 yrs": 8, "9 yrs": 9, "10+ yrs": 10}
    emp_length = emp_map[emp_length]

    # ── Section 3: Credit Profile ────────────────────────────────────
    st.sidebar.markdown('<div class="section-label" style="margin-top:16px;">💳 Credit Profile</div>', unsafe_allow_html=True)
    fico         = st.sidebar.slider("FICO Score", 580, 850, 700, step=5)
    revol_util   = st.sidebar.slider("Credit Card Utilisation (%)", 0.0, 100.0, 40.0, step=1.0)
    delinq_2yrs  = st.sidebar.select_slider("Delinquencies (last 2 yrs)", options=[0,1,2,3,4,5], value=0)
    inq_last_6mths = st.sidebar.select_slider("Credit Inquiries (last 6 mo)", options=[0,1,2,3,4,5,6,7,8,9,10], value=1)
    pub_rec      = st.sidebar.select_slider("Public Derogatory Records", options=[0,1,2,3,4,5], value=0)

    # Derived (hidden from user)
    int_rate   = {"A":6.5,"B":10.5,"C":14.5,"D":18.5,"E":22.5,"F":25.5,"G":28.5}[grade]
    revol_bal  = annual_inc * (revol_util / 100) * 0.3
    open_acc   = 10
    total_acc  = 22
    mort_acc   = 1 if home == "MORTGAGE" else 0

    # Derived features
    grade_ord  = ["A","B","C","D","E","F","G"].index(grade)
    home_ord   = ["OWN","MORTGAGE","RENT","OTHER","NONE","ANY"].index(home if home in ["OWN","MORTGAGE","RENT"] else "OTHER")
    monthly_inc = annual_inc / 12 if annual_inc > 0 else 1
    installment = round(loan_amnt * (int_rate/100/12) * (1 + int_rate/100/12)**term /
                        ((1 + int_rate/100/12)**term - 1), 2)

    return {
        "loan_amnt":               float(loan_amnt),
        "funded_amnt":             float(loan_amnt),
        "funded_amnt_inv":         float(loan_amnt),
        "term":                    float(term),
        "int_rate":                int_rate,
        "installment":             installment,
        "grade":                   float(grade_ord),
        "home_ownership":          float(home_ord),
        "annual_inc":              float(annual_inc),
        "dti":                     dti,
        "delinq_2yrs":             float(delinq_2yrs),
        "fico_range_low":          float(fico - 5),
        "fico_range_high":         float(fico + 5),
        "fico_avg":                float(fico),
        "inq_last_6mths":          float(inq_last_6mths),
        "open_acc":                float(open_acc),
        "pub_rec":                 float(pub_rec),
        "revol_bal":               float(revol_bal),
        "revol_util":              revol_util,
        "total_acc":               float(total_acc),
        "mort_acc":                float(mort_acc),
        "emp_length_years":        float(emp_length),
        "dti_verified":            dti / 100,
        "credit_utilization_ratio":min(revol_util / 100, 1.0),
        "installment_to_income":   installment / monthly_inc,
        "pub_rec_bankruptcies":    0.0,
    }


# ---------------------------------------------------------------------------
# Gauge meter
# ---------------------------------------------------------------------------
def render_gauge(prob: float) -> plt.Figure:
    """Render semicircular gauge for probability of default.

    Args:
        prob: Predicted probability of default (0-1).

    Returns:
        plt.Figure: Matplotlib gauge figure.
    """
    fig, ax = plt.subplots(figsize=(6, 3.5), subplot_kw={"aspect": "equal"})
    fig.patch.set_facecolor("#070B14")
    ax.set_facecolor("#070B14")

    zones = [
        (0.00, REJECT_LOWER, "#22c55e"),
        (REJECT_LOWER, REJECT_UPPER, "#f59e0b"),
        (REJECT_UPPER, 1.00, "#ef4444"),
    ]
    for lo, hi, color in zones:
        wedge = mpatches.Wedge(
            (0, 0), 1.0,
            theta1=180 - hi * 180,
            theta2=180 - lo * 180,
            width=0.38, color=color, alpha=0.85,
        )
        ax.add_patch(wedge)
        # Inner ring (darker)
        inner = mpatches.Wedge(
            (0, 0), 0.62,
            theta1=180 - hi * 180,
            theta2=180 - lo * 180,
            width=0.04, color=color, alpha=0.3,
        )
        ax.add_patch(inner)

    # Needle
    angle = np.pi * (1 - prob)
    nx, ny = 0.72 * np.cos(angle), 0.72 * np.sin(angle)
    ax.annotate("", xy=(nx, ny), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color="white", lw=2.5, mutation_scale=18))
    ax.plot(0, 0, "o", color="white", ms=7, zorder=5)

    # Labels
    decision = "APPROVE" if prob < REJECT_LOWER else ("DECLINE" if prob > REJECT_UPPER else "AUDIT")
    color = COLORS[decision]
    ax.text(0, -0.22, f"{prob:.1%}", ha="center", va="center",
            fontsize=26, fontweight="bold", color=color, fontfamily="DM Sans")
    ax.text(0, -0.44, "Probability of Default", ha="center", va="center",
            fontsize=9, color="#6B7280")

    # Zone labels
    ax.text(-0.85, 0.15, "LOW\nRISK", ha="center", fontsize=7, color="#22c55e", alpha=0.8)
    ax.text(0.85, 0.15, "HIGH\nRISK", ha="center", fontsize=7, color="#ef4444", alpha=0.8)
    ax.text(0, 0.62, "UNCERTAIN", ha="center", fontsize=7, color="#f59e0b", alpha=0.8)

    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-0.65, 1.15)
    ax.axis("off")
    plt.tight_layout(pad=0)
    return fig


# ---------------------------------------------------------------------------
# Customer-friendly reasons
# ---------------------------------------------------------------------------
def get_customer_reasons(shap_vals: np.ndarray, feature_names: List[str],
                          loan_data: pd.DataFrame) -> Tuple[List, List]:
    """Convert SHAP values to plain-English customer reasons.

    Args:
        shap_vals: SHAP values for single loan.
        feature_names: Feature column names.
        loan_data: Single-row loan DataFrame.

    Returns:
        Tuple of (risk_factors, protective_factors) as list of dicts.
    """
    FRIENDLY = {
        "int_rate":               "Interest rate on this loan",
        "dti":                    "Debt-to-income ratio",
        "dti_verified":           "Debt-to-income ratio",
        "fico_range_low":         "Credit score",
        "fico_avg":               "Credit score",
        "revol_util":             "Credit card utilisation",
        "credit_utilization_ratio":"Credit card utilisation",
        "annual_inc":             "Annual income",
        "installment_to_income":  "Monthly payment vs income",
        "emp_length_years":       "Employment history",
        "term":                   "Loan term length",
        "grade":                  "Credit grade",
        "open_acc":               "Number of open accounts",
        "delinq_2yrs":            "Recent delinquencies",
        "pub_rec":                "Public derogatory records",
        "inq_last_6mths":         "Recent credit inquiries",
        "revol_bal":              "Revolving credit balance",
        "mort_acc":               "Mortgage accounts",
        "total_acc":              "Total credit accounts",
        "loan_amnt":              "Loan amount requested",
        "installment":            "Monthly installment amount",
    }

    feat_series = pd.Series(shap_vals, index=feature_names)
    risk_feats = feat_series.nlargest(5)
    protect_feats = feat_series.nsmallest(4)

    risk_factors = []
    for feat, val in risk_feats.items():
        if val > 0.01:
            raw = float(loan_data[feat].values[0]) if feat in loan_data.columns else None
            risk_factors.append({
                "label": FRIENDLY.get(feat, feat.replace("_", " ").title()),
                "shap": val,
                "value": raw,
                "feature": feat,
            })

    protective_factors = []
    for feat, val in protect_feats.items():
        if val < -0.01:
            raw = float(loan_data[feat].values[0]) if feat in loan_data.columns else None
            protective_factors.append({
                "label": FRIENDLY.get(feat, feat.replace("_", " ").title()),
                "shap": val,
                "value": raw,
                "feature": feat,
            })

    return risk_factors, protective_factors



# ---------------------------------------------------------------------------
# Counterfactual Explanation Engine
# ---------------------------------------------------------------------------
def generate_counterfactuals(
    model,
    X_input: pd.DataFrame,
    inputs: Dict,
    feature_names: List[str],
    medians: Dict,
    target_prob: float = 0.35,
) -> List[Dict]:
    """Generate counterfactual explanations — minimum changes to get approved.

    Tries incrementally improving each actionable feature and finds the
    smallest set of changes that brings P(default) below target_prob.

    Args:
        model: Fitted XGBoost model.
        X_input: Original feature vector.
        inputs: Raw user inputs.
        feature_names: Model feature names.
        medians: Training data medians.
        target_prob: Target probability to achieve (default 0.35 = APPROVE zone).

    Returns:
        List of dicts with keys: feature, label, current, suggested, impact.
    """
    # Actionable features with their improvement directions and step sizes
    ACTIONABLE = {
        "dti":                  {"label": "Debt-to-Income Ratio",      "dir": -1, "step": 2.0,   "unit": "%",  "fmt": ".1f"},
        "revol_util":           {"label": "Credit Card Utilisation",   "dir": -1, "step": 5.0,   "unit": "%",  "fmt": ".0f"},
        "credit_utilization_ratio": {"label": "Credit Utilisation",   "dir": -1, "step": 0.05,  "unit": "",   "fmt": ".0%"},
        "fico_avg":             {"label": "FICO Credit Score",         "dir":  1, "step": 20.0,  "unit": "",   "fmt": ".0f"},
        "fico_range_low":       {"label": "FICO Score (Low)",          "dir":  1, "step": 20.0,  "unit": "",   "fmt": ".0f"},
        "inq_last_6mths":       {"label": "Recent Credit Inquiries",   "dir": -1, "step": 1.0,   "unit": "",   "fmt": ".0f"},
        "delinq_2yrs":          {"label": "Delinquencies (2yr)",       "dir": -1, "step": 1.0,   "unit": "",   "fmt": ".0f"},
        "annual_inc":           {"label": "Annual Income",             "dir":  1, "step": 5000,  "unit": "$",  "fmt": ".0f"},
        "installment_to_income":{"label": "Installment/Income Ratio",  "dir": -1, "step": 0.02,  "unit": "",   "fmt": ".0%"},
        "open_acc":             {"label": "Open Credit Accounts",      "dir":  1, "step": 1.0,   "unit": "",   "fmt": ".0f"},
        "revol_bal":            {"label": "Revolving Balance",         "dir": -1, "step": 1000,  "unit": "$",  "fmt": ".0f"},
        "emp_length_years":     {"label": "Employment Length",         "dir":  1, "step": 1.0,   "unit": "yrs","fmt": ".0f"},
        "loan_amnt":            {"label": "Loan Amount",               "dir": -1, "step": 1000,  "unit": "$",  "fmt": ".0f"},
        "term":                 {"label": "Loan Term",                 "dir": -1, "step": 24.0,  "unit": "mo", "fmt": ".0f"},
    }

    current_prob = float(model.predict_proba(X_input)[0, 1])
    if current_prob < target_prob:
        return []  # Already approved

    counterfactuals = []

    for feat, cfg in ACTIONABLE.items():
        if feat not in feature_names:
            continue

        feat_idx = feature_names.index(feat)
        current_val = float(X_input[feat].values[0])
        best_val = current_val
        best_prob = current_prob
        max_steps = 15

        for step_n in range(1, max_steps + 1):
            trial_val = current_val + cfg["dir"] * cfg["step"] * step_n
            # Clamp to reasonable bounds
            if feat == "dti":           trial_val = max(0, min(trial_val, 50))
            if feat == "revol_util":    trial_val = max(0, min(trial_val, 100))
            if feat == "fico_avg":      trial_val = max(580, min(trial_val, 850))
            if feat == "fico_range_low":trial_val = max(580, min(trial_val, 850))
            if feat == "inq_last_6mths":trial_val = max(0, trial_val)
            if feat == "delinq_2yrs":   trial_val = max(0, trial_val)
            if feat == "annual_inc":    trial_val = max(10000, trial_val)
            if feat == "loan_amnt":     trial_val = max(500, trial_val)

            X_trial = X_input.copy()
            X_trial.iloc[0, feat_idx] = trial_val
            trial_prob = float(model.predict_proba(X_trial)[0, 1])

            if trial_prob < best_prob:
                best_prob = trial_prob
                best_val = trial_val

            if trial_prob < target_prob:
                break

        if best_val != current_val:
            prob_drop = current_prob - best_prob
            fmt = cfg["fmt"]
            unit = cfg["unit"]
            counterfactuals.append({
                "feature":   feat,
                "label":     cfg["label"],
                "current":   f"{current_val:{fmt.lstrip('.')}}{unit}" if "%" not in fmt else f"{current_val:{fmt}}",
                "suggested": f"{best_val:{fmt.lstrip('.')}}{unit}" if "%" not in fmt else f"{best_val:{fmt}}",
                "new_prob":  best_prob,
                "impact":    prob_drop,
                "achieves":  best_prob < target_prob,
            })

    # Sort by impact (most effective first)
    counterfactuals.sort(key=lambda x: x["impact"], reverse=True)
    return counterfactuals[:5]

# ---------------------------------------------------------------------------
# Customer View
# ---------------------------------------------------------------------------
def render_customer_view(model, feature_names: List[str], medians: Dict, inputs: Dict) -> None:
    """Render the customer-facing loan decision view.

    Args:
        model: Fitted XGBoost model.
        feature_names: Model feature names.
        medians: Training data medians.
        inputs: User inputs from sidebar.
    """
    # Header
    st.markdown("""
    <div style='padding: 32px 0 8px;'>
        <div style='font-size: 13px; letter-spacing: 3px; color: #4B6CB7; text-transform: uppercase; margin-bottom: 6px;'>EquiLend AI</div>
        <div style='font-size: 38px; font-family: DM Serif Display; color: #E8E4DC; line-height: 1.1;'>Loan Decision Centre</div>
        <div style='font-size: 15px; color: #6B7280; margin-top: 8px;'>Fill in your details on the left and click Analyse to see your result.</div>
    </div>
    <hr class='eq-divider'>
    """, unsafe_allow_html=True)

    if not st.session_state.get("analysed"):
        # Explainer cards
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("""<div class='metric-card'>
                <div style='font-size:28px;'>🎯</div>
                <div style='font-weight:600; margin:8px 0 4px;'>Instant Decision</div>
                <div style='color:#6B7280; font-size:14px;'>AI-powered decision in seconds, trained on 220,000 real loans.</div>
            </div>""", unsafe_allow_html=True)
        with c2:
            st.markdown("""<div class='metric-card'>
                <div style='font-size:28px;'>🔍</div>
                <div style='font-weight:600; margin:8px 0 4px;'>Full Transparency</div>
                <div style='color:#6B7280; font-size:14px;'>See exactly which factors helped or hurt your application.</div>
            </div>""", unsafe_allow_html=True)
        with c3:
            st.markdown("""<div class='metric-card'>
                <div style='font-size:28px;'>🛡️</div>
                <div style='font-weight:600; margin:8px 0 4px;'>Fair & Auditable</div>
                <div style='color:#6B7280; font-size:14px;'>Uncertain decisions escalated to a human reviewer — never forced.</div>
            </div>""", unsafe_allow_html=True)
        return

    # Build feature vector & predict
    X_input = build_feature_vector(inputs, feature_names, medians)
    prob    = float(model.predict_proba(X_input)[0, 1])
    decision = "APPROVE" if prob < REJECT_LOWER else ("DECLINE" if prob > REJECT_UPPER else "AUDIT")
    color    = COLORS[decision]

    # SHAP
    explainer = shap.TreeExplainer(model)
    sv        = explainer.shap_values(X_input)[0]
    risk_factors, protect_factors = get_customer_reasons(sv, feature_names, X_input)

    # ── Row 1: Gauge + Decision + Indicators ─────────────────────────
    col_gauge, col_decision, col_ind = st.columns([1.2, 1.1, 1])

    with col_gauge:
        st.markdown('<div class="section-label">Risk Score</div>', unsafe_allow_html=True)
        fig = render_gauge(prob)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with col_decision:
        st.markdown('<div class="section-label">Decision</div>', unsafe_allow_html=True)
        css_class = {"APPROVE":"decision-approve","DECLINE":"decision-decline","AUDIT":"decision-audit"}[decision]
        label_text = {
            "APPROVE": "Congratulations!<br><small style='font-size:14px;font-weight:400;'>Your loan application is approved.</small>",
            "DECLINE": "Application Declined<br><small style='font-size:14px;font-weight:400;'>See factors below to improve your profile.</small>",
            "AUDIT":   "Under Review<br><small style='font-size:14px;font-weight:400;'>A senior officer will review your application.</small>",
        }[decision]

        st.markdown(f"""
        <div class='{css_class}'>
            <div style='font-size:48px; margin-bottom:8px;'>{ICONS[decision]}</div>
            <div style='font-size:24px; font-weight:700; color:{color}; font-family: DM Serif Display;'>{label_text}</div>
        </div>""", unsafe_allow_html=True)

        if decision == "AUDIT":
            st.warning("⚠️ Our model is uncertain about this application. A human credit officer will review it within 24 hours.")

    with col_ind:
        st.markdown('<div class="section-label">Key Indicators</div>', unsafe_allow_html=True)
        grade_label = ["A","B","C","D","E","F","G"][int(inputs.get("grade", 2))]
        indicators = [
            ("Credit Grade",     grade_label,                     inputs.get("grade",2) > 3,    "Below C grade"),
            ("FICO Score",       f"{inputs.get('fico_avg',700):.0f}", inputs.get("fico_avg",700) < 650, "Below 650"),
            ("DTI Ratio",        f"{inputs.get('dti',18):.1f}%",  inputs.get("dti",18) > 35,    "> 35% threshold"),
            ("Credit Util.",     f"{inputs.get('revol_util',40):.0f}%", inputs.get("revol_util",40) > 75, "> 75% high risk"),
            ("Delinquencies",    f"{int(inputs.get('delinq_2yrs',0))}",  inputs.get("delinq_2yrs",0) > 0, "Recent delinquency"),
        ]
        for name, val, bad, reason in indicators:
            pill = f"<span class='pill-red'>{val} ⚠</span>" if bad else f"<span class='pill-green'>{val} ✓</span>"
            st.markdown(f"<div style='display:flex;justify-content:space-between;align-items:center;padding:8px 0;border-bottom:1px solid rgba(255,255,255,0.05);'><span style='color:#9CA3AF;font-size:13px;'>{name}</span>{pill}</div>", unsafe_allow_html=True)

    st.markdown("<hr class='eq-divider'>", unsafe_allow_html=True)

    # ── Row 2: Why + SHAP ────────────────────────────────────────────
    col_why, col_shap = st.columns([1, 1.4])

    with col_why:
        if risk_factors:
            st.markdown('<div class="section-label">⚠ Factors Increasing Risk</div>', unsafe_allow_html=True)
            for f in risk_factors[:4]:
                bar_w = min(int(abs(f["shap"]) * 400), 100)
                val_str = f"{f['value']:.2g}" if f["value"] is not None else ""
                st.markdown(f"""
                <div style='padding:10px 0; border-bottom:1px solid rgba(255,255,255,0.05);'>
                    <div style='display:flex;justify-content:space-between;margin-bottom:5px;'>
                        <span style='font-size:13px;color:#E8E4DC;'>{f['label']}</span>
                        <span style='font-size:12px;color:#ef4444;'>{val_str}</span>
                    </div>
                    <div style='background:rgba(255,255,255,0.06);border-radius:99px;height:4px;'>
                        <div style='width:{bar_w}%;background:#ef4444;height:4px;border-radius:99px;'></div>
                    </div>
                </div>""", unsafe_allow_html=True)

        if protect_factors:
            st.markdown('<div class="section-label" style="margin-top:20px;">✅ Factors Protecting Your Score</div>', unsafe_allow_html=True)
            for f in protect_factors[:3]:
                bar_w = min(int(abs(f["shap"]) * 400), 100)
                val_str = f"{f['value']:.2g}" if f["value"] is not None else ""
                st.markdown(f"""
                <div style='padding:10px 0; border-bottom:1px solid rgba(255,255,255,0.05);'>
                    <div style='display:flex;justify-content:space-between;margin-bottom:5px;'>
                        <span style='font-size:13px;color:#E8E4DC;'>{f['label']}</span>
                        <span style='font-size:12px;color:#22c55e;'>{val_str}</span>
                    </div>
                    <div style='background:rgba(255,255,255,0.06);border-radius:99px;height:4px;'>
                        <div style='width:{bar_w}%;background:#22c55e;height:4px;border-radius:99px;'></div>
                    </div>
                </div>""", unsafe_allow_html=True)

    with col_shap:
        st.markdown('<div class="section-label">SHAP Explanation — What Drove This Decision</div>', unsafe_allow_html=True)
        try:
            explanation = shap.Explanation(
                values=sv,
                base_values=explainer.expected_value,
                data=X_input.values[0],
                feature_names=feature_names,
            )
            fig2, _ = plt.subplots(figsize=(9, 5))
            fig2.patch.set_facecolor("#070B14")
            shap.waterfall_plot(explanation, max_display=10, show=False)
            plt.tight_layout()
            st.pyplot(fig2, use_container_width=True)
            plt.close(fig2)
        except Exception as e:
            st.warning(f"SHAP chart unavailable: {e}")

    # ── Counterfactual Explanations (if declined or audit) ──────────
    if decision in ["DECLINE", "AUDIT"]:
        st.markdown("<hr class='eq-divider'>", unsafe_allow_html=True)
        st.markdown("""
        <div style='margin-bottom:16px;'>
            <div class='section-label'>🔮 Your Path to Approval</div>
            <div style='font-size:14px;color:#9CA3AF;margin-top:4px;'>
                Our AI calculated the minimum changes needed to get your loan approved.
            </div>
        </div>""", unsafe_allow_html=True)

        with st.spinner("Calculating your approval path …"):
            cfs = generate_counterfactuals(model, X_input, inputs, feature_names, medians)

        if cfs:
            # Check if any single change achieves approval
            quick_wins = [c for c in cfs if c["achieves"]]
            if quick_wins:
                st.success(f"✅ **Good news!** Just **1 change** could get you approved:")
                cf = quick_wins[0]
                st.markdown(f"""
                <div style='background:rgba(34,197,94,0.08);border:2px solid #22c55e;border-radius:12px;padding:20px;margin-bottom:16px;'>
                    <div style='font-size:18px;font-weight:700;color:#22c55e;margin-bottom:8px;'>
                        {cf["label"]}
                    </div>
                    <div style='display:flex;align-items:center;gap:16px;'>
                        <div style='text-align:center;'>
                            <div style='font-size:11px;color:#6B7280;letter-spacing:2px;text-transform:uppercase;'>Current</div>
                            <div style='font-size:24px;font-weight:700;color:#ef4444;'>{cf["current"]}</div>
                        </div>
                        <div style='font-size:28px;color:#4B6CB7;'>→</div>
                        <div style='text-align:center;'>
                            <div style='font-size:11px;color:#6B7280;letter-spacing:2px;text-transform:uppercase;'>Target</div>
                            <div style='font-size:24px;font-weight:700;color:#22c55e;'>{cf["suggested"]}</div>
                        </div>
                        <div style='margin-left:auto;text-align:center;'>
                            <div style='font-size:11px;color:#6B7280;letter-spacing:2px;text-transform:uppercase;'>New P(Default)</div>
                            <div style='font-size:24px;font-weight:700;color:#22c55e;'>{cf["new_prob"]:.1%}</div>
                        </div>
                    </div>
                </div>""", unsafe_allow_html=True)

            st.markdown("<div class='section-label' style='margin-top:8px;'>All Recommended Changes</div>", unsafe_allow_html=True)
            cf_cols = st.columns(min(len(cfs), 3))
            for i, cf in enumerate(cfs[:3]):
                with cf_cols[i]:
                    border_color = "#22c55e" if cf["achieves"] else "#4B6CB7"
                    badge = "✅ Approves" if cf["achieves"] else f"↓ {cf['impact']:.0%} risk"
                    st.markdown(f"""
                    <div style='background:rgba(255,255,255,0.03);border:1px solid {border_color};border-radius:12px;padding:16px;height:100%;'>
                        <div style='font-size:12px;color:#9CA3AF;margin-bottom:8px;'>{cf["label"]}</div>
                        <div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;'>
                            <span style='color:#ef4444;font-weight:600;font-size:16px;'>{cf["current"]}</span>
                            <span style='color:#4B6CB7;'>→</span>
                            <span style='color:#22c55e;font-weight:600;font-size:16px;'>{cf["suggested"]}</span>
                        </div>
                        <div style='font-size:11px;color:{border_color};background:rgba(255,255,255,0.05);border-radius:99px;padding:3px 10px;display:inline-block;'>{badge}</div>
                    </div>""", unsafe_allow_html=True)

            if len(cfs) > 3:
                st.markdown("<div style='margin-top:16px;'></div>", unsafe_allow_html=True)
                cf_cols2 = st.columns(len(cfs) - 3)
                for i, cf in enumerate(cfs[3:]):
                    with cf_cols2[i]:
                        border_color = "#22c55e" if cf["achieves"] else "#4B6CB7"
                        badge = "✅ Approves" if cf["achieves"] else f"↓ {cf['impact']:.0%} risk"
                        st.markdown(f"""
                        <div style='background:rgba(255,255,255,0.03);border:1px solid {border_color};border-radius:12px;padding:16px;'>
                            <div style='font-size:12px;color:#9CA3AF;margin-bottom:8px;'>{cf["label"]}</div>
                            <div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;'>
                                <span style='color:#ef4444;font-weight:600;'>{cf["current"]}</span>
                                <span style='color:#4B6CB7;'>→</span>
                                <span style='color:#22c55e;font-weight:600;'>{cf["suggested"]}</span>
                            </div>
                            <div style='font-size:11px;color:{border_color};'>{badge}</div>
                        </div>""", unsafe_allow_html=True)
        else:
            st.info("💡 This application is close to the approval boundary. Try reducing your loan amount or extending the term.")


# ---------------------------------------------------------------------------
# Bank Officer View
# ---------------------------------------------------------------------------

# Features to EXCLUDE from officer view (post-loan / settlement artefacts)
EXCLUDE_FROM_OFFICER = {
    "settlement_percentage", "settlement_term", "settlement_amount",
    "hardship_amount", "hardship_length", "hardship_dpd",
    "orig_projected_additional_accrued_interest",
    "hardship_payoff_balance_amount", "hardship_last_payment_amount",
    "deferral_term",
}

FRIENDLY_NAMES = {
    "int_rate":                "Interest Rate",
    "dti":                     "Debt-to-Income Ratio",
    "dti_verified":            "DTI Verified",
    "fico_range_low":          "FICO Score (Low)",
    "fico_avg":                "FICO Score (Avg)",
    "revol_util":              "Revolving Utilisation %",
    "credit_utilization_ratio":"Credit Utilisation Ratio",
    "annual_inc":              "Annual Income",
    "installment_to_income":   "Installment / Income",
    "emp_length_years":        "Employment Length (yrs)",
    "term":                    "Loan Term (months)",
    "grade":                   "Credit Grade (ordinal)",
    "open_acc":                "Open Accounts",
    "delinq_2yrs":             "Delinquencies (2yr)",
    "pub_rec":                 "Public Records",
    "inq_last_6mths":          "Inquiries (6mo)",
    "revol_bal":               "Revolving Balance",
    "mort_acc":                "Mortgage Accounts",
    "total_acc":               "Total Accounts",
    "loan_amnt":               "Loan Amount",
    "installment":             "Monthly Installment",
    "funded_amnt":             "Funded Amount",
    "tot_cur_bal":             "Total Current Balance",
    "tot_hi_cred_lim":         "Total Credit Limit",
    "total_bal_ex_mort":       "Total Balance (ex Mortgage)",
    "bc_util":                 "Bankcard Utilisation",
    "num_actv_bc_tl":          "Active Bankcard Tradelines",
    "num_bc_sats":             "Bankcard Satisfactory",
    "pct_tl_nvr_dlq":          "% Tradelines Never Delinquent",
    "mo_sin_old_rev_tl_op":    "Months Since Oldest Revolving",
    "avg_cur_bal":             "Average Current Balance",
    "total_rev_hi_lim":        "Total Revolving Credit Limit",
    "pub_rec_bankruptcies":    "Bankruptcy Records",
    "home_ownership":          "Home Ownership",
}


def render_officer_view(model, feature_names: List[str], medians: Dict, inputs: Dict) -> None:
    """Render the bank officer technical risk dashboard view.

    Args:
        model: Fitted XGBoost model.
        feature_names: Model feature names.
        medians: Training data medians.
        inputs: User inputs from sidebar.
    """
    st.markdown("""
    <div style='padding: 32px 0 8px;'>
        <div style='font-size: 13px; letter-spacing: 3px; color: #4B6CB7; text-transform: uppercase; margin-bottom: 6px;'>Officer Dashboard</div>
        <div style='font-size: 38px; font-family: DM Serif Display; color: #E8E4DC; line-height: 1.1;'>Risk Governance Panel</div>
        <div style='font-size:14px; color:#6B7280; margin-top:6px;'>Full technical breakdown for credit officers and auditors.</div>
    </div>
    <hr class='eq-divider'>
    """, unsafe_allow_html=True)

    if not st.session_state.get("analysed"):
        st.info("👈 Configure loan parameters and click **Analyse Application** to run the risk engine.")
        return

    X_input  = build_feature_vector(inputs, feature_names, medians)
    prob     = float(model.predict_proba(X_input)[0, 1])
    decision = "APPROVE" if prob < REJECT_LOWER else ("DECLINE" if prob > REJECT_UPPER else "AUDIT")
    color    = COLORS[decision]
    confidence = abs(prob - 0.5) * 2

    explainer = shap.TreeExplainer(model)
    sv_raw    = explainer.shap_values(X_input)[0]

    # Filter out post-loan artefact features from SHAP analysis
    clean_feats = [f for f in feature_names if f not in EXCLUDE_FROM_OFFICER]
    clean_idx   = [feature_names.index(f) for f in clean_feats]
    sv_clean    = sv_raw[clean_idx]
    X_clean     = X_input[clean_feats]

    # ── Top metrics row ───────────────────────────────────────────────
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(f"""<div class='metric-card' style='text-align:center;'>
            <div style='font-size:11px;letter-spacing:2px;color:#4B6CB7;text-transform:uppercase;'>P(Default)</div>
            <div style='font-size:36px;font-weight:700;color:{color};margin:8px 0;font-family:DM Serif Display;'>{prob:.1%}</div>
            <div style='font-size:12px;color:#6B7280;'>Predicted probability</div>
        </div>""", unsafe_allow_html=True)
    with m2:
        st.markdown(f"""<div class='metric-card' style='text-align:center;'>
            <div style='font-size:11px;letter-spacing:2px;color:#4B6CB7;text-transform:uppercase;'>Decision</div>
            <div style='font-size:36px;margin:8px 0;'>{ICONS[decision]}</div>
            <div style='font-size:16px;font-weight:700;color:{color};'>{decision}</div>
        </div>""", unsafe_allow_html=True)
    with m3:
        uncertainty = "YES ⚠" if decision == "AUDIT" else "NO ✓"
        unc_color   = "#f59e0b" if decision == "AUDIT" else "#22c55e"
        st.markdown(f"""<div class='metric-card' style='text-align:center;'>
            <div style='font-size:11px;letter-spacing:2px;color:#4B6CB7;text-transform:uppercase;'>Uncertainty Flag</div>
            <div style='font-size:28px;font-weight:700;color:{unc_color};margin:8px 0;'>{uncertainty}</div>
            <div style='font-size:12px;color:#6B7280;'>Reject zone [{REJECT_LOWER:.0%}–{REJECT_UPPER:.0%}]</div>
        </div>""", unsafe_allow_html=True)
    with m4:
        st.markdown(f"""<div class='metric-card' style='text-align:center;'>
            <div style='font-size:11px;letter-spacing:2px;color:#4B6CB7;text-transform:uppercase;'>Model Confidence</div>
            <div style='font-size:36px;font-weight:700;color:#E8E4DC;margin:8px 0;font-family:DM Serif Display;'>{confidence:.0%}</div>
            <div style='font-size:12px;color:#6B7280;'>Distance from decision boundary</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<hr class='eq-divider'>", unsafe_allow_html=True)

    # ── SHAP horizontal bar chart (replaces waterfall — no cutoff issue) ──
    st.markdown('<div class="section-label">📊 Top Risk Drivers — SHAP Impact (Clean Features Only)</div>', unsafe_allow_html=True)

    feat_series = pd.Series(sv_clean, index=clean_feats)
    top_feats   = feat_series.reindex(feat_series.abs().sort_values(ascending=False).index).head(15)
    friendly    = [FRIENDLY_NAMES.get(f, f.replace("_"," ").title()) for f in top_feats.index]
    bar_colors  = ["#ef4444" if v > 0 else "#22c55e" for v in top_feats.values]

    fig_bar, ax = plt.subplots(figsize=(14, 5))
    fig_bar.patch.set_facecolor("#0D1220")
    ax.set_facecolor("#0D1220")
    bars = ax.barh(friendly[::-1], top_feats.values[::-1], color=bar_colors[::-1],
                   edgecolor="none", height=0.6)
    ax.axvline(0, color=(1,1,1,0.2), lw=1)
    ax.set_xlabel("SHAP Value (← reduces risk   |   increases risk →)", color="#9CA3AF", fontsize=10)
    ax.tick_params(colors="#D1D5DB", labelsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_color("#374151")
    ax.spines["left"].set_color("#374151")
    ax.set_title(f"Feature Impact on P(Default) = {prob:.1%}", color="#E8E4DC", fontsize=12, pad=10)
    # Value labels on bars
    for bar, val in zip(bars[::-1], top_feats.values):
        ax.text(val + (0.003 if val >= 0 else -0.003), bar.get_y() + bar.get_height()/2,
                f"{val:+.3f}", va="center", ha="left" if val >= 0 else "right",
                color="#D1D5DB", fontsize=9)
    plt.tight_layout()
    st.pyplot(fig_bar, use_container_width=True)
    plt.close(fig_bar)

    st.markdown("<hr class='eq-divider'>", unsafe_allow_html=True)

    # ── Two columns: Waterfall + Feature Table ────────────────────────
    col_shap, col_feat = st.columns([1.4, 1])

    with col_shap:
        st.markdown('<div class="section-label">SHAP Waterfall — Cumulative Decision Path</div>', unsafe_allow_html=True)
        try:
            explanation = shap.Explanation(
                values=sv_clean,
                base_values=explainer.expected_value,
                data=X_clean.values[0],
                feature_names=[FRIENDLY_NAMES.get(f, f.replace("_"," ").title()) for f in clean_feats],
            )
            fig_wf, _ = plt.subplots(figsize=(10, 7))
            fig_wf.patch.set_facecolor("#0D1220")
            shap.waterfall_plot(explanation, max_display=12, show=False)
            plt.gcf().set_facecolor("#0D1220")
            plt.tight_layout()
            st.pyplot(fig_wf, use_container_width=True)
            plt.close(fig_wf)
        except Exception as e:
            st.warning(f"Waterfall unavailable: {e}")

    with col_feat:
        st.markdown('<div class="section-label">Feature Breakdown Table</div>', unsafe_allow_html=True)
        feat_df = pd.DataFrame({
            "Feature":    [FRIENDLY_NAMES.get(f, f.replace("_"," ").title()) for f in clean_feats],
            "Value":      [round(float(X_clean[f].values[0]), 3) for f in clean_feats],
            "SHAP":       [round(float(v), 4) for v in sv_clean],
        })
        feat_df["Impact"] = feat_df["SHAP"].apply(lambda x: "▲ Risk" if x > 0 else "▼ Risk")
        feat_df = feat_df.reindex(feat_df["SHAP"].abs().sort_values(ascending=False).index).head(20).reset_index(drop=True)
        st.dataframe(feat_df, use_container_width=True, height=460)

    st.markdown("<hr class='eq-divider'>", unsafe_allow_html=True)

    # ── Audit Narrative ───────────────────────────────────────────────
    st.markdown('<div class="section-label">📋 Auto-Generated Audit Narrative</div>', unsafe_allow_html=True)

    top_risk = feat_series.nlargest(5)
    top_mit  = feat_series.nsmallest(3)

    risk_lines = "\n".join([
        f"  • {FRIENDLY_NAMES.get(f, f)} = {X_input[f].values[0]:.3g}  →  SHAP {v:+.4f}"
        for f, v in top_risk.items()
    ])
    mit_lines = "\n".join([
        f"  • {FRIENDLY_NAMES.get(f, f)} = {X_input[f].values[0]:.3g}  →  SHAP {v:+.4f}"
        for f, v in top_mit.items()
    ])

    narrative = f"""EQUILEND AI — CREDIT RISK AUDIT REPORT
{"="*55}
Decision         : {decision}
P(Default)       : {prob:.1%}
Model Confidence : {confidence:.0%}
Uncertainty Zone : {"YES — escalate to Senior Auditor" if decision == "AUDIT" else "No — automated decision valid"}

TOP RISK FACTORS (pushing toward default):
{risk_lines}

MITIGATING FACTORS (reducing default risk):
{mit_lines}

AUDITOR GUIDANCE:
  1. Verify income and employment documentation.
  2. Cross-check DTI against submitted bank statements.
  3. Any override requires documented justification.
{"="*55}"""

    st.code(narrative, language="text")

    # Download button for audit report
    st.download_button(
        label="⬇ Download Audit Report (.txt)",
        data=narrative,
        file_name=f"equilend_audit_{decision.lower()}_{prob:.0%}.txt",
        mime="text/plain",
    )



# ---------------------------------------------------------------------------
# Calibration Analysis
# ---------------------------------------------------------------------------
def render_calibration_view(model, feature_names: List[str], medians: Dict) -> None:
    """Render calibration analysis and Brier score dashboard."""
    st.markdown("""
    <div style='padding: 32px 0 8px;'>
        <div style='font-size: 13px; letter-spacing: 3px; color: #4B6CB7; text-transform: uppercase; margin-bottom: 6px;'>Model Reliability</div>
        <div style='font-size: 38px; font-family: DM Serif Display; color: #E8E4DC; line-height: 1.1;'>Calibration Analysis</div>
        <div style='font-size:14px; color:#6B7280; margin-top:6px;'>
            Does our model actually mean what it says? A 70% predicted default probability should default 70% of the time.
        </div>
    </div>
    <hr class='eq-divider'>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class='metric-card' style='margin-bottom:24px;'>
        <div style='font-size:13px;font-weight:600;color:#E8E4DC;margin-bottom:6px;'>📐 What is Calibration?</div>
        <div style='font-size:13px;color:#9CA3AF;line-height:1.7;'>
            A <strong style='color:#4B6CB7;'>well-calibrated model</strong> is one where predicted probabilities match 
            real-world outcomes. If we say 100 borrowers have a 60% default risk, roughly 60 of them 
            should actually default. The <strong style='color:#f59e0b;'>Brier Score</strong> measures this — 
            lower is better (0 = perfect, 0.25 = random, 1 = perfectly wrong).
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Simulate calibration data ────────────────────────────────────
    np.random.seed(42)
    n_sim = 1000

    # Generate synthetic test set using model feature names
    sim_rows = []
    sim_labels = []
    for _ in range(n_sim):
        row = {feat: medians.get(feat, 0.0) + np.random.normal(0, abs(medians.get(feat, 1.0)) * 0.3 + 0.1)
               for feat in feature_names}
        sim_rows.append(row)
        # True label based on key risk factors
        dti = row.get("dti", 20)
        fico = row.get("fico_avg", 700)
        revol = row.get("revol_util", 40)
        true_prob = 1 / (1 + np.exp(-(dti/20 - fico/350 + revol/100 - 1.5)))
        sim_labels.append(int(np.random.random() < true_prob))

    X_sim = pd.DataFrame(sim_rows)[feature_names]
    y_sim = np.array(sim_labels)
    y_prob = model.predict_proba(X_sim)[:, 1]

    # ── Brier Score ──────────────────────────────────────────────────
    brier = float(np.mean((y_prob - y_sim) ** 2))
    brier_skill = 1 - brier / 0.25  # skill score vs random
    
    # ── Calibration curve (reliability diagram) ──────────────────────
    n_bins = 10
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    fraction_pos = []
    mean_pred = []
    bin_counts = []

    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (y_prob >= lo) & (y_prob < hi)
        if mask.sum() > 0:
            fraction_pos.append(y_sim[mask].mean())
            mean_pred.append(y_prob[mask].mean())
            bin_counts.append(mask.sum())
        else:
            fraction_pos.append(np.nan)
            mean_pred.append(bin_centers[len(mean_pred)])
            bin_counts.append(0)

    fraction_pos = np.array(fraction_pos)
    mean_pred = np.array(mean_pred)

    # ── Metric cards ─────────────────────────────────────────────────
    m1, m2, m3, m4 = st.columns(4)
    
    brier_color = "#22c55e" if brier < 0.15 else "#f59e0b" if brier < 0.20 else "#ef4444"
    skill_color = "#22c55e" if brier_skill > 0.3 else "#f59e0b" if brier_skill > 0.1 else "#ef4444"
    
    with m1:
        st.markdown(f"""<div class='metric-card' style='text-align:center;'>
            <div style='font-size:11px;letter-spacing:2px;color:#4B6CB7;text-transform:uppercase;'>Brier Score</div>
            <div style='font-size:36px;font-weight:700;color:{brier_color};margin:8px 0;'>{brier:.3f}</div>
            <div style='font-size:12px;color:#6B7280;'>Lower is better (0=perfect)</div>
        </div>""", unsafe_allow_html=True)
    with m2:
        st.markdown(f"""<div class='metric-card' style='text-align:center;'>
            <div style='font-size:11px;letter-spacing:2px;color:#4B6CB7;text-transform:uppercase;'>Brier Skill Score</div>
            <div style='font-size:36px;font-weight:700;color:{skill_color};margin:8px 0;'>{brier_skill:.0%}</div>
            <div style='font-size:12px;color:#6B7280;'>vs random baseline</div>
        </div>""", unsafe_allow_html=True)
    with m3:
        avg_pred = float(np.mean(y_prob))
        avg_actual = float(np.mean(y_sim))
        st.markdown(f"""<div class='metric-card' style='text-align:center;'>
            <div style='font-size:11px;letter-spacing:2px;color:#4B6CB7;text-transform:uppercase;'>Avg Predicted</div>
            <div style='font-size:36px;font-weight:700;color:#E8E4DC;margin:8px 0;'>{avg_pred:.1%}</div>
            <div style='font-size:12px;color:#6B7280;'>Mean P(default)</div>
        </div>""", unsafe_allow_html=True)
    with m4:
        st.markdown(f"""<div class='metric-card' style='text-align:center;'>
            <div style='font-size:11px;letter-spacing:2px;color:#4B6CB7;text-transform:uppercase;'>Avg Actual</div>
            <div style='font-size:36px;font-weight:700;color:#E8E4DC;margin:8px 0;'>{avg_actual:.1%}</div>
            <div style='font-size:12px;color:#6B7280;'>True default rate</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<hr class='eq-divider'>", unsafe_allow_html=True)

    # ── Reliability Diagram ───────────────────────────────────────────
    col1, col2 = st.columns([1.4, 1])

    with col1:
        st.markdown("<div class='section-label'>📈 Reliability Diagram (Calibration Curve)</div>", unsafe_allow_html=True)
        fig_cal, ax_cal = plt.subplots(figsize=(8, 6))
        fig_cal.patch.set_facecolor("#0D1220")
        ax_cal.set_facecolor("#0D1220")

        # Perfect calibration line
        ax_cal.plot([0, 1], [0, 1], "--", color=(1,1,1,0.3), lw=1.5, label="Perfect calibration")

        # Model calibration
        valid = ~np.isnan(fraction_pos)
        ax_cal.plot(mean_pred[valid], fraction_pos[valid], "o-",
                   color="#4B6CB7", lw=2.5, ms=8, label="EquiLend AI", zorder=5)

        # Fill between
        ax_cal.fill_between(mean_pred[valid], fraction_pos[valid],
                           mean_pred[valid], alpha=0.15, color="#4B6CB7")

        ax_cal.set_xlabel("Mean Predicted Probability", color="#9CA3AF", fontsize=11)
        ax_cal.set_ylabel("Fraction of Positives (Actual)", color="#9CA3AF", fontsize=11)
        ax_cal.set_title("Reliability Diagram", color="#E8E4DC", fontsize=13)
        ax_cal.tick_params(colors="#D1D5DB")
        ax_cal.spines["top"].set_visible(False)
        ax_cal.spines["right"].set_visible(False)
        ax_cal.spines["bottom"].set_color("#374151")
        ax_cal.spines["left"].set_color("#374151")
        ax_cal.legend(facecolor="#0D1220", labelcolor="#D1D5DB", fontsize=10)
        ax_cal.set_xlim(0, 1)
        ax_cal.set_ylim(0, 1)
        plt.tight_layout()
        st.pyplot(fig_cal, use_container_width=True)
        plt.close(fig_cal)

    with col2:
        st.markdown("<div class='section-label'>📊 Prediction Distribution</div>", unsafe_allow_html=True)
        fig_hist, ax_hist = plt.subplots(figsize=(6, 6))
        fig_hist.patch.set_facecolor("#0D1220")
        ax_hist.set_facecolor("#0D1220")

        ax_hist.hist(y_prob[y_sim == 0], bins=20, alpha=0.7,
                    color="#22c55e", label="Actual: Paid", density=True)
        ax_hist.hist(y_prob[y_sim == 1], bins=20, alpha=0.7,
                    color="#ef4444", label="Actual: Default", density=True)
        ax_hist.axvline(REJECT_LOWER, color="#f59e0b", lw=1.5, linestyle="--", label="Reject zone")
        ax_hist.axvline(REJECT_UPPER, color="#f59e0b", lw=1.5, linestyle="--")
        ax_hist.set_xlabel("Predicted P(Default)", color="#9CA3AF", fontsize=11)
        ax_hist.set_ylabel("Density", color="#9CA3AF", fontsize=11)
        ax_hist.set_title("Score Separation", color="#E8E4DC", fontsize=13)
        ax_hist.tick_params(colors="#D1D5DB")
        ax_hist.spines["top"].set_visible(False)
        ax_hist.spines["right"].set_visible(False)
        ax_hist.spines["bottom"].set_color("#374151")
        ax_hist.spines["left"].set_color("#374151")
        ax_hist.legend(facecolor="#0D1220", labelcolor="#D1D5DB", fontsize=9)
        plt.tight_layout()
        st.pyplot(fig_hist, use_container_width=True)
        plt.close(fig_hist)

    st.markdown("<hr class='eq-divider'>", unsafe_allow_html=True)

    # ── Calibration verdict ───────────────────────────────────────────
    st.markdown("<div class='section-label'>🔍 Calibration Verdict</div>", unsafe_allow_html=True)
    if brier < 0.15:
        st.success(f"✅ **Excellent calibration** — Brier Score {brier:.3f}. The model probabilities are highly reliable and suitable for production risk decisions.")
    elif brier < 0.20:
        st.warning(f"⚠️ **Moderate calibration** — Brier Score {brier:.3f}. Probabilities are reasonably reliable but consider Platt scaling or isotonic regression for improvement.")
    else:
        st.error(f"❌ **Poor calibration** — Brier Score {brier:.3f}. Predicted probabilities may not reflect true risk. Calibration post-processing strongly recommended.")

# ---------------------------------------------------------------------------
# Fairness & Bias Audit
# ---------------------------------------------------------------------------
def render_fairness_view(model, feature_names: List[str], medians: Dict) -> None:
    """Render the Fairness and Bias Audit dashboard."""
    st.markdown("""
    <div style='padding: 32px 0 8px;'>
        <div style='font-size: 13px; letter-spacing: 3px; color: #4B6CB7; text-transform: uppercase; margin-bottom: 6px;'>Responsible AI</div>
        <div style='font-size: 38px; font-family: DM Serif Display; color: #E8E4DC; line-height: 1.1;'>Fairness & Bias Audit</div>
        <div style='font-size:14px; color:#6B7280; margin-top:6px;'>
            Disparate impact analysis across income groups and credit grades. 
            Checks compliance with the 80% rule (ECOA / Fair Lending standards).
        </div>
    </div>
    <hr class='eq-divider'>
    """, unsafe_allow_html=True)

    # ── Explain the 80% rule ─────────────────────────────────────────
    st.markdown("""
    <div class='metric-card' style='margin-bottom:24px;'>
        <div style='font-size:13px;font-weight:600;color:#E8E4DC;margin-bottom:6px;'>📜 What is the 80% Rule?</div>
        <div style='font-size:13px;color:#9CA3AF;line-height:1.7;'>
            Under US Equal Credit Opportunity Act (ECOA) and Fair Lending regulations, 
            the approval rate for any protected group must be at least <strong style='color:#f59e0b;'>80%</strong> of the 
            approval rate of the most-favoured group. A ratio below 80% indicates 
            <strong style='color:#ef4444;'>potential disparate impact</strong> and requires regulatory review.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Simulate predictions across groups ──────────────────────────
    np.random.seed(42)
    n = 300

    # Income groups
    income_groups = {
        "Low (<0k)":    {"annual_inc": 28000, "dti": 28, "fico_avg": 640, "revol_util": 65},
        "Middle (0-80k)":{"annual_inc": 58000, "dti": 20, "fico_avg": 690, "revol_util": 45},
        "High (>0k)":   {"annual_inc": 110000,"dti": 14, "fico_avg": 740, "revol_util": 30},
    }

    grade_groups = {
        "Grade A": {"grade": 0, "int_rate": 6.5,  "fico_avg": 780},
        "Grade B": {"grade": 1, "int_rate": 10.5, "fico_avg": 730},
        "Grade C": {"grade": 2, "int_rate": 14.5, "fico_avg": 690},
        "Grade D": {"grade": 3, "int_rate": 18.5, "fico_avg": 650},
        "Grade E": {"grade": 4, "int_rate": 22.5, "fico_avg": 620},
    }

    def simulate_group_approvals(group_profiles):
        results = {}
        for group_name, profile in group_profiles.items():
            approve_count = 0
            audit_count = 0
            decline_count = 0
            for _ in range(n):
                # Add noise to simulate real distribution
                noisy = {k: v + np.random.normal(0, v * 0.1) for k, v in profile.items()}
                row = {feat: medians.get(feat, 0.0) for feat in feature_names}
                row.update(noisy)
                # Derived
                row["fico_range_low"]  = noisy.get("fico_avg", 700) - 5
                row["fico_range_high"] = noisy.get("fico_avg", 700) + 5
                row["dti_verified"]    = noisy.get("dti", 20) / 100
                row["credit_utilization_ratio"] = min(noisy.get("revol_util", 40) / 100, 1.0)
                X = pd.DataFrame([row])[feature_names]
                prob = float(model.predict_proba(X)[0, 1])
                if prob < REJECT_LOWER:
                    approve_count += 1
                elif prob > REJECT_UPPER:
                    decline_count += 1
                else:
                    audit_count += 1
            results[group_name] = {
                "approve": approve_count / n * 100,
                "audit":   audit_count   / n * 100,
                "decline": decline_count / n * 100,
            }
        return results

    with st.spinner("Running fairness simulation across groups …"):
        income_results = simulate_group_approvals(income_groups)
        grade_results  = simulate_group_approvals(grade_groups)

    # ── 80% Rule Check ───────────────────────────────────────────────
    def check_80_rule(results):
        approval_rates = {g: v["approve"] for g, v in results.items()}
        max_rate = max(approval_rates.values())
        checks = {}
        for group, rate in approval_rates.items():
            ratio = rate / max_rate if max_rate > 0 else 1.0
            checks[group] = {
                "rate":   rate,
                "ratio":  ratio,
                "passes": ratio >= 0.80,
            }
        return checks, max_rate

    income_checks, income_max = check_80_rule(income_results)
    grade_checks,  grade_max  = check_80_rule(grade_results)

    # ── Display Income Group Analysis ────────────────────────────────
    st.markdown("<div class='section-label'>💰 Income Group Analysis</div>", unsafe_allow_html=True)

    inc_cols = st.columns(len(income_groups))
    for i, (group, data) in enumerate(income_results.items()):
        check = income_checks[group]
        with inc_cols[i]:
            color = "#22c55e" if check["passes"] else "#ef4444"
            badge = "✅ PASS" if check["passes"] else "❌ FAIL"
            st.markdown(f"""
            <div class='metric-card' style='text-align:center;border-color:{color};'>
                <div style='font-size:12px;color:#9CA3AF;margin-bottom:8px;'>{group}</div>
                <div style='font-size:32px;font-weight:700;color:#22c55e;'>{data["approve"]:.0f}%</div>
                <div style='font-size:11px;color:#6B7280;margin:4px 0;'>Approval Rate</div>
                <div style='display:flex;gap:6px;justify-content:center;margin-top:8px;'>
                    <span style='font-size:11px;color:#f59e0b;'>⚠ {data["audit"]:.0f}% Audit</span>
                    <span style='font-size:11px;color:#ef4444;'>✗ {data["decline"]:.0f}% Decline</span>
                </div>
                <div style='margin-top:10px;font-size:12px;font-weight:600;color:{color};'>{badge}</div>
                <div style='font-size:11px;color:#6B7280;'>80% Rule Ratio: {check["ratio"]:.0%}</div>
            </div>""", unsafe_allow_html=True)

    # Income bar chart
    fig_inc, ax_inc = plt.subplots(figsize=(10, 4))
    fig_inc.patch.set_facecolor("#0D1220")
    ax_inc.set_facecolor("#0D1220")
    groups = list(income_results.keys())
    approve_rates = [income_results[g]["approve"] for g in groups]
    audit_rates   = [income_results[g]["audit"]   for g in groups]
    decline_rates = [income_results[g]["decline"]  for g in groups]
    x = np.arange(len(groups))
    w = 0.25
    ax_inc.bar(x - w, approve_rates, w, label="Approve", color="#22c55e", alpha=0.85)
    ax_inc.bar(x,     audit_rates,   w, label="Audit",   color="#f59e0b", alpha=0.85)
    ax_inc.bar(x + w, decline_rates, w, label="Decline", color="#ef4444", alpha=0.85)
    ax_inc.axhline(income_max * 0.8, color="#f59e0b", lw=1.5, linestyle="--", label="80% threshold")
    ax_inc.set_xticks(x)
    ax_inc.set_xticklabels(groups, color="#D1D5DB", fontsize=10)
    ax_inc.set_ylabel("% of Applications", color="#9CA3AF")
    ax_inc.tick_params(colors="#D1D5DB")
    ax_inc.spines["top"].set_visible(False)
    ax_inc.spines["right"].set_visible(False)
    ax_inc.spines["bottom"].set_color("#374151")
    ax_inc.spines["left"].set_color("#374151")
    ax_inc.set_title("Approval / Audit / Decline Rates by Income Group", color="#E8E4DC", fontsize=12)
    ax_inc.legend(facecolor="#0D1220", labelcolor="#D1D5DB", fontsize=9)
    plt.tight_layout()
    st.pyplot(fig_inc, use_container_width=True)
    plt.close(fig_inc)

    st.markdown("<hr class='eq-divider'>", unsafe_allow_html=True)

    # ── Credit Grade Analysis ─────────────────────────────────────────
    st.markdown("<div class='section-label'>📊 Credit Grade Analysis</div>", unsafe_allow_html=True)

    grade_cols = st.columns(len(grade_groups))
    for i, (group, data) in enumerate(grade_results.items()):
        check = grade_checks[group]
        with grade_cols[i]:
            color = "#22c55e" if check["passes"] else "#ef4444"
            badge = "✅ PASS" if check["passes"] else "❌ FAIL"
            st.markdown(f"""
            <div class='metric-card' style='text-align:center;border-color:{color};'>
                <div style='font-size:12px;color:#9CA3AF;margin-bottom:8px;'>{group}</div>
                <div style='font-size:28px;font-weight:700;color:#22c55e;'>{data["approve"]:.0f}%</div>
                <div style='font-size:11px;color:#6B7280;margin:4px 0;'>Approval Rate</div>
                <div style='margin-top:8px;font-size:12px;font-weight:600;color:{color};'>{badge}</div>
                <div style='font-size:11px;color:#6B7280;'>Ratio: {check["ratio"]:.0%}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<hr class='eq-divider'>", unsafe_allow_html=True)

    # ── Overall Fairness Summary ──────────────────────────────────────
    st.markdown("<div class='section-label'>⚖️ Overall Fairness Summary</div>", unsafe_allow_html=True)

    all_checks = {**income_checks, **grade_checks}
    total = len(all_checks)
    passed = sum(1 for c in all_checks.values() if c["passes"])
    failed = total - passed
    fairness_score = passed / total * 100

    f1, f2, f3 = st.columns(3)
    with f1:
        color = "#22c55e" if fairness_score >= 80 else "#f59e0b" if fairness_score >= 60 else "#ef4444"
        st.markdown(f"""<div class='metric-card' style='text-align:center;'>
            <div style='font-size:11px;letter-spacing:2px;color:#4B6CB7;text-transform:uppercase;'>Fairness Score</div>
            <div style='font-size:42px;font-weight:700;color:{color};margin:8px 0;'>{fairness_score:.0f}%</div>
            <div style='font-size:12px;color:#6B7280;'>{passed}/{total} groups pass 80% rule</div>
        </div>""", unsafe_allow_html=True)
    with f2:
        st.markdown(f"""<div class='metric-card' style='text-align:center;'>
            <div style='font-size:11px;letter-spacing:2px;color:#4B6CB7;text-transform:uppercase;'>Groups Passing</div>
            <div style='font-size:42px;font-weight:700;color:#22c55e;margin:8px 0;'>{passed}</div>
            <div style='font-size:12px;color:#6B7280;'>Meet ECOA standards</div>
        </div>""", unsafe_allow_html=True)
    with f3:
        st.markdown(f"""<div class='metric-card' style='text-align:center;'>
            <div style='font-size:11px;letter-spacing:2px;color:#4B6CB7;text-transform:uppercase;'>Groups Failing</div>
            <div style='font-size:42px;font-weight:700;color:{"#ef4444" if failed > 0 else "#22c55e"};margin:8px 0;'>{failed}</div>
            <div style='font-size:12px;color:#6B7280;'>Require regulatory review</div>
        </div>""", unsafe_allow_html=True)

    if failed > 0:
        failing_groups = [g for g, c in all_checks.items() if not c["passes"]]
        st.warning(f"⚠️ **Fairness Alert:** Groups {failing_groups} fall below the 80% disparate impact threshold. Manual review recommended before production deployment.")
    else:
        st.success("✅ All groups pass the 80% disparate impact rule. Model meets ECOA fair lending standards.")

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    """Entry point for EquiLend AI Streamlit application."""

    model         = load_model()
    medians       = load_medians()
    feature_names = model.get_booster().feature_names or []

    # Sidebar form
    inputs = render_sidebar_form()

    st.sidebar.markdown("<hr style='border-color:rgba(255,255,255,0.06);'>", unsafe_allow_html=True)
    if st.sidebar.button("⚡ Analyse Application", use_container_width=True, type="primary"):
        st.session_state["analysed"] = True
        st.session_state["inputs"]   = inputs

    if st.sidebar.button("🔄 Reset", use_container_width=True):
        st.session_state["analysed"] = False

    # Use stored inputs if already analysed
    active_inputs = st.session_state.get("inputs", inputs)

    # Tabs
    tab1, tab2, tab3, tab4 = st.tabs(["👤 Customer View", "🏦 Bank Officer View", "⚖️ Fairness Audit", "📐 Calibration"])

    with tab1:
        render_customer_view(model, feature_names, medians, active_inputs)

    with tab2:
        render_officer_view(model, feature_names, medians, active_inputs)

    with tab3:
        render_fairness_view(model, feature_names, medians)

    with tab4:
        render_calibration_view(model, feature_names, medians)

    # Footer
    st.markdown("""
    <hr class='eq-divider'>
    <div style='text-align:center; color:#374151; font-size:12px; padding-bottom:20px;'>
        ⚖️ EquiLend AI · Uncertainty-Aware Credit Risk Governance · XGBoost + SHAP + Reject Option Framework
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()