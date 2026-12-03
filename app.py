"""Streamlit dashboard for the educational fraud-detection demo."""
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path("models/fraud_model.joblib")
DATA_PATH = Path("data/transactions.csv")

st.set_page_config(page_title="Payment Fraud Detection", page_icon="🛡️", layout="wide")

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    saved = joblib.load(MODEL_PATH)
    return saved["model"], saved["features"]

st.title("🛡️ Digital Payment Fraud Detection")
st.caption("A beginner-friendly machine-learning college project using Random Forest.")

st.warning(
    "Educational demo only. The included dataset is synthetic. "
    "This tool must not be used to approve, block, or investigate real payments."
)

loaded = load_model()
if loaded is None:
    st.error("Model file not found. In the terminal, run: python generate_data.py && python train_model.py")
    st.stop()

model, features = loaded

tab1, tab2, tab3 = st.tabs(["Single transaction", "Batch CSV check", "Project dashboard"])

with tab1:
    st.subheader("Check one transaction")
    with st.form("transaction_form"):
        c1, c2, c3 = st.columns(3)
        amount = c1.number_input("Transaction amount (₹)", min_value=1.0, value=2500.0, step=100.0)
        hour = c2.slider("Transaction hour", 0, 23, 14)
        tx_count = c3.number_input("Transactions in last 24 hours", min_value=0, max_value=100, value=3)
        distance = c1.number_input("Distance from usual location (km)", min_value=0.0, value=5.0, step=1.0)
        new_device = c2.selectbox("New device?", ["No", "Yes"])
        merchant_risk = c3.slider("Merchant risk score", 0.0, 1.0, 0.2, 0.05)
        submitted = st.form_submit_button("Analyse transaction")

    if submitted:
        row = pd.DataFrame([{
            "amount": amount,
            "hour": hour,
            "transactions_last_24h": tx_count,
            "distance_from_usual_km": distance,
            "is_new_device": 1 if new_device == "Yes" else 0,
            "merchant_risk_score": merchant_risk,
        }])[features]
        probability = float(model.predict_proba(row)[0][1])
        prediction = int(probability >= 0.5)
        if prediction:
            st.error(f"⚠️ Model prediction: POSSIBLE FRAUD — estimated demo score {probability:.1%}")
        else:
            st.success(f"✅ Model prediction: LIKELY LEGITIMATE — estimated demo score {probability:.1%}")
        st.caption("The score is a model output, not a verified probability of criminal activity.")

with tab2:
    st.subheader("Upload transaction records")
    st.write("CSV must contain these columns: " + ", ".join(features))
    uploaded = st.file_uploader("Choose a CSV file", type=["csv"])
    if uploaded:
        try:
            batch = pd.read_csv(uploaded)
            missing = [col for col in features if col not in batch.columns]
            if missing:
                st.error("Missing columns: " + ", ".join(missing))
            else:
                batch_features = batch[features].copy()
                batch["fraud_score"] = model.predict_proba(batch_features)[:, 1]
                batch["prediction"] = batch["fraud_score"].apply(
                    lambda score: "Possible Fraud" if score >= 0.5 else "Likely Legitimate"
                )
                st.dataframe(batch, use_container_width=True)
                st.download_button(
                    "Download results CSV",
                    batch.to_csv(index=False).encode("utf-8"),
                    file_name="fraud_predictions.csv",
                    mime="text/csv",
                )
        except Exception as exc:
            st.error(f"Could not read this CSV: {exc}")

with tab3:
    st.subheader("Dataset and model overview")
    if DATA_PATH.exists():
        data = pd.read_csv(DATA_PATH)
        a, b, c = st.columns(3)
        a.metric("Total demo transactions", f"{len(data):,}")
        b.metric("Synthetic fraud cases", f"{int(data['is_fraud'].sum()):,}")
        c.metric("Synthetic fraud rate", f"{data['is_fraud'].mean():.1%}")
        st.write("Fraud label distribution")
        st.bar_chart(data["is_fraud"].value_counts().rename(index={0: "Legitimate", 1: "Fraud"}))
        st.write("Sample transactions")
        st.dataframe(data.head(10), use_container_width=True)
    else:
        st.info("Dataset preview will appear after running generate_data.py.")

st.divider()
st.caption("Built with Python, Pandas, Scikit-learn, Joblib and Streamlit | Student learning project")
