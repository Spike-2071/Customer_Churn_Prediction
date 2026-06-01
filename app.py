"""
Customer Churn Prediction App
==============================
A Streamlit application that predicts customer churn using a trained XGBoost model.
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import pickle
import os

# ─────────────────────────────────────────────
# PAGE CONFIGURATION
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CUSTOM CSS — clean, professional dark theme
# ─────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'IBM Plex Sans', sans-serif;
    }

    /* Main background */
    .stApp {
        background: #0f1117;
        color: #e8eaf0;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: #161b27;
        border-right: 1px solid #2a2f3e;
    }
    [data-testid="stSidebar"] * {
        color: #c5cad8 !important;
    }

    /* Page title */
    .page-title {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 2.2rem;
        font-weight: 600;
        color: #7ee8fa;
        letter-spacing: -0.5px;
        margin-bottom: 0.15rem;
    }
    .page-subtitle {
        font-size: 0.95rem;
        color: #6b7280;
        margin-bottom: 2rem;
        font-weight: 300;
    }

    /* Section headers */
    .section-header {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.75rem;
        font-weight: 600;
        color: #7ee8fa;
        text-transform: uppercase;
        letter-spacing: 2px;
        padding: 0.4rem 0;
        border-bottom: 1px solid #2a2f3e;
        margin-bottom: 1rem;
        margin-top: 1.5rem;
    }

    /* Input widgets */
    .stSelectbox label, .stNumberInput label, .stSlider label {
        font-size: 0.82rem !important;
        color: #9ca3af !important;
        font-weight: 400 !important;
    }
    .stSelectbox > div > div,
    .stNumberInput > div > div > input {
        background: #1c2131 !important;
        border: 1px solid #2a2f3e !important;
        color: #e8eaf0 !important;
        border-radius: 6px !important;
    }

    /* Predict button */
    .stButton > button {
        background: linear-gradient(135deg, #7ee8fa 0%, #80ff72 100%);
        color: #0f1117;
        font-family: 'IBM Plex Mono', monospace;
        font-weight: 600;
        font-size: 0.95rem;
        border: none;
        border-radius: 8px;
        padding: 0.7rem 2.5rem;
        width: 100%;
        transition: opacity 0.2s;
        letter-spacing: 0.5px;
    }
    .stButton > button:hover {
        opacity: 0.88;
        color: #0f1117;
    }

    /* Result cards */
    .result-card {
        background: #1c2131;
        border: 1px solid #2a2f3e;
        border-radius: 12px;
        padding: 1.5rem 1.8rem;
        margin-bottom: 1rem;
    }
    .result-label {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 2px;
        color: #6b7280;
        margin-bottom: 0.3rem;
        font-family: 'IBM Plex Mono', monospace;
    }
    .result-value {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 2rem;
        font-weight: 600;
    }
    .churn-yes  { color: #f87171; }
    .churn-no   { color: #34d399; }
    .prob-value { color: #fbbf24; }

    /* Risk badge */
    .risk-badge {
        display: inline-block;
        border-radius: 6px;
        padding: 0.3rem 0.9rem;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.85rem;
        font-weight: 600;
        margin-top: 0.3rem;
    }
    .risk-low    { background: #064e3b; color: #6ee7b7; border: 1px solid #059669; }
    .risk-medium { background: #451a03; color: #fcd34d; border: 1px solid #d97706; }
    .risk-high   { background: #450a0a; color: #fca5a5; border: 1px solid #dc2626; }

    /* Progress bar override */
    .stProgress > div > div {
        border-radius: 4px;
    }

    /* Divider */
    hr { border-color: #2a2f3e; }

    /* Info / warning boxes */
    .stAlert { border-radius: 8px; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# LOAD MODEL & FEATURE COLUMNS
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model...")
def load_artifacts():
    """Load the trained XGBoost model and saved feature columns."""
    errors = []

    model = None
    if os.path.exists("best_xgb_churn_model.joblib"):
        try:
            model = joblib.load("best_xgb_churn_model.joblib")
        except Exception as e:
            errors.append(f"best_xgb_churn_model.joblib: {e}")
    else:
        errors.append("best_xgb_churn_model.joblib not found in working directory.")

    feature_columns = None
    if os.path.exists("feature_columns.pkl"):
        try:
            with open("feature_columns.pkl", "rb") as f:
                feature_columns = pickle.load(f)
        except Exception as e:
            errors.append(f"feature_columns.pkl: {e}")
    else:
        errors.append("feature_columns.pkl not found in working directory.")

    return model, feature_columns, errors


model, feature_columns, load_errors = load_artifacts()


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📡 About This App")
    st.markdown("""
This tool predicts the likelihood of a telecom customer churning (cancelling their service),
based on their account attributes and usage patterns.

---

**Model:** XGBoost Classifier  
**Preprocessing:** One-hot encoding via `pd.get_dummies()`  
**Dataset:** Telco Customer Churn

---

**Risk Categories**
- 🟢 **Low** — 0–30% probability  
- 🟡 **Medium** — 30–70% probability  
- 🔴 **High** — 70–100% probability  

---

**How to use**
1. Fill in all customer fields on the right.
2. Click **Predict Churn**.
3. Review the prediction, probability, and risk level.

---
    """)

    if load_errors:
        st.error("⚠️ Loading issues detected — see main panel.")

    st.markdown("---")
    st.caption("Place `best_xgb_churn_model.joblib` and `feature_columns.pkl` in the same directory as `app.py`, then restart the app.")


# ─────────────────────────────────────────────
# PAGE HEADER
# ─────────────────────────────────────────────
st.markdown('<p class="page-title">Customer Churn Predictor</p>', unsafe_allow_html=True)
st.markdown('<p class="page-subtitle">Enter customer details below and click Predict Churn to get an instant churn risk assessment.</p>', unsafe_allow_html=True)

# Show model loading errors prominently
if load_errors:
    for err in load_errors:
        st.error(f"🚫 {err}")
    st.info("You can still interact with the form, but predictions require both files to be present.")
    st.divider()


# ─────────────────────────────────────────────
# INPUT FORM
# ─────────────────────────────────────────────
st.markdown('<div class="section-header">Customer Demographics</div>', unsafe_allow_html=True)
col1, col2, col3 = st.columns(3)

with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
with col2:
    senior_citizen = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
with col3:
    partner = st.selectbox("Partner", ["Yes", "No"])

col4, col5, col6 = st.columns(3)
with col4:
    dependents = st.selectbox("Dependents", ["Yes", "No"])
with col5:
    tenure = st.number_input("Tenure (months)", min_value=0, max_value=120, value=12, step=1)
with col6:
    st.empty()  # spacer

# ── Phone & Internet Services ──
st.markdown('<div class="section-header">Phone & Internet Services</div>', unsafe_allow_html=True)
col7, col8, col9 = st.columns(3)

with col7:
    phone_service = st.selectbox("Phone Service", ["Yes", "No"])
with col8:
    multiple_lines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
with col9:
    internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

# ── Add-On Services ──
st.markdown('<div class="section-header">Add-On Services</div>', unsafe_allow_html=True)
col10, col11, col12 = st.columns(3)

with col10:
    online_security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
with col11:
    online_backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
with col12:
    device_protection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])

col13, col14, col15 = st.columns(3)
with col13:
    tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
with col14:
    streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
with col15:
    streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])

# ── Billing & Contract ──
st.markdown('<div class="section-header">Billing & Contract</div>', unsafe_allow_html=True)
col16, col17, col18 = st.columns(3)

with col16:
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
with col17:
    paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
with col18:
    payment_method = st.selectbox(
        "Payment Method",
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
    )

col19, col20, _ = st.columns(3)
with col19:
    monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=500.0, value=65.0, step=0.5, format="%.2f")
with col20:
    total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0, value=800.0, step=1.0, format="%.2f")

st.divider()

# ─────────────────────────────────────────────
# PREDICT BUTTON
# ─────────────────────────────────────────────
predict_clicked = st.button("🔍 Predict Churn")

if predict_clicked:
    if model is None or feature_columns is None:
        st.error("Cannot make a prediction — model or feature columns failed to load. Check the errors above.")
    else:
        try:
            # ── 1. Build raw input DataFrame ──
            input_data = {
                "gender":           [gender],
                "SeniorCitizen":    [senior_citizen],
                "Partner":          [partner],
                "Dependents":       [dependents],
                "tenure":           [tenure],
                "PhoneService":     [phone_service],
                "MultipleLines":    [multiple_lines],
                "InternetService":  [internet_service],
                "OnlineSecurity":   [online_security],
                "OnlineBackup":     [online_backup],
                "DeviceProtection": [device_protection],
                "TechSupport":      [tech_support],
                "StreamingTV":      [streaming_tv],
                "StreamingMovies":  [streaming_movies],
                "Contract":         [contract],
                "PaperlessBilling": [paperless_billing],
                "PaymentMethod":    [payment_method],
                "MonthlyCharges":   [monthly_charges],
                "TotalCharges":     [total_charges],
            }
            df_input = pd.DataFrame(input_data)

            # ── 2. Identify categorical columns for get_dummies ──
            # Exclude numeric columns that don't need encoding
            numeric_cols = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
            categorical_cols = [c for c in df_input.columns if c not in numeric_cols]

            # ── 3. Apply pd.get_dummies (same as training preprocessing) ──
            df_encoded = pd.get_dummies(df_input, columns=categorical_cols)

            # ── 4. Add any missing columns (present in training but absent here) ──
            for col in feature_columns:
                if col not in df_encoded.columns:
                    df_encoded[col] = 0

            # ── 5. Reorder columns to exactly match training feature order ──
            df_encoded = df_encoded[feature_columns]

            # ── 6. Make prediction ──
            prediction = model.predict(df_encoded)[0]                  # 0 = No Churn, 1 = Churn
            proba      = model.predict_proba(df_encoded)[0]            # [prob_no_churn, prob_churn]
            churn_prob = float(proba[1]) * 100                         # percentage

            # ── 7. Determine risk category ──
            if churn_prob < 30:
                risk_label = "Low Risk"
                risk_class = "risk-low"
                risk_emoji = "🟢"
            elif churn_prob < 70:
                risk_label = "Medium Risk"
                risk_class = "risk-medium"
                risk_emoji = "🟡"
            else:
                risk_label = "High Risk"
                risk_class = "risk-high"
                risk_emoji = "🔴"

            churn_text  = "Churn" if prediction == 1 else "No Churn"
            churn_class = "churn-yes" if prediction == 1 else "churn-no"

            # ─────────────────────────────────────────────
            # DISPLAY RESULTS
            # ─────────────────────────────────────────────
            st.markdown('<div class="section-header">Prediction Results</div>', unsafe_allow_html=True)

            res1, res2, res3 = st.columns(3)

            with res1:
                st.markdown(f"""
                <div class="result-card">
                    <div class="result-label">Prediction</div>
                    <div class="result-value {churn_class}">{churn_text}</div>
                </div>
                """, unsafe_allow_html=True)

            with res2:
                st.markdown(f"""
                <div class="result-card">
                    <div class="result-label">Churn Probability</div>
                    <div class="result-value prob-value">{churn_prob:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)

            with res3:
                st.markdown(f"""
                <div class="result-card">
                    <div class="result-label">Risk Category</div>
                    <div style="margin-top:0.5rem">
                        <span class="risk-badge {risk_class}">{risk_emoji} {risk_label}</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            # Probability progress bar
            st.markdown("**Churn Probability Gauge**")
            st.progress(int(churn_prob))

            # Friendly interpretation
            if prediction == 1:
                st.warning(
                    f"⚠️ This customer has a **{churn_prob:.1f}%** probability of churning. "
                    "Consider a targeted retention campaign or personalised offer."
                )
            else:
                st.success(
                    f"✅ This customer is likely to stay, with only a **{churn_prob:.1f}%** churn probability. "
                    "Standard engagement practices should suffice."
                )

        except Exception as e:
            st.error(f"❌ Prediction failed: {e}")
            st.exception(e)