import streamlit as st
import pickle
import numpy as np
import pandas as pd

# -------------------------------
# Page Configuration
# -------------------------------
st.set_page_config(
    page_title="Gold Price Prediction System",
    layout="wide"
)

# -------------------------------
# Load Model (NO CACHING)
# -------------------------------
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# -------------------------------
# Sidebar
# -------------------------------
with st.sidebar:
    st.title("💰 Gold Predictor")

    st.write(
        "This application predicts **Gold Price (USD)** using a "
        "**Machine Learning Random Forest model** trained on "
        "economic indicators."
    )

    st.markdown("### 📌 Indicators Used")
    st.markdown("""
    - 📈 S&P 500 Index (SPX)
    - 🛢️ Crude Oil ETF (USO)
    - 🥈 Silver ETF (SLV)
    - 💱 EUR/USD Exchange Rate
    """)

# -------------------------------
# Main Title
# -------------------------------
st.markdown("## 💰 Gold Price Prediction System")
st.write("Enter market values below and click **Predict** to see results.")

# -------------------------------
# User Inputs
# -------------------------------
st.subheader("📥 Enter Market Values")

col1, col2 = st.columns(2)

with col1:
    spx = st.number_input("📈 S&P 500 Index (SPX)", value=1500.0)
    uso = st.number_input("🛢️ Crude Oil ETF (USO)", value=30.0)

with col2:
    slv = st.number_input("🥈 Silver ETF (SLV)", value=20.0)
    eurusd = st.number_input("💱 EUR/USD Exchange Rate", value=1.2)

# -------------------------------
# Input Validation (OPTION 4)
# -------------------------------
warnings = []

if not (1000 <= spx <= 6000):
    warnings.append("⚠️ SPX value looks unrealistic.")

if not (10 <= uso <= 100):
    warnings.append("⚠️ USO value looks unrealistic.")

if not (10 <= slv <= 50):
    warnings.append("⚠️ SLV value looks unrealistic.")

if not (0.8 <= eurusd <= 1.5):
    warnings.append("⚠️ EUR/USD value looks unrealistic.")

if warnings:
    for w in warnings:
        st.warning(w)

# -------------------------------
# Store Previous Inputs (OPTION 3)
# -------------------------------
if "previous_inputs" not in st.session_state:
    st.session_state.previous_inputs = None

# -------------------------------
# Prediction
# -------------------------------
if st.button("🔮 Predict Gold Price"):

    input_data = np.array([[spx, uso, slv, eurusd]])
    prediction = model.predict(input_data)[0]

    st.success(f"💎 **Predicted Gold Price:** ${prediction:.2f}")

    # -------------------------------
    # OPTION 1: Input Value Bar Chart
    # -------------------------------
    st.subheader("📊 Input Value Overview")

    chart_df = pd.DataFrame({
        "Indicator": ["SPX", "USO", "SLV", "EUR/USD"],
        "Value": [spx, uso, slv, eurusd]
    })

    st.bar_chart(chart_df.set_index("Indicator"))

    # -------------------------------
    # OPTION 3: Comparison Insight
    # -------------------------------
    if st.session_state.previous_inputs is not None:
        prev = st.session_state.previous_inputs

        st.subheader("🔄 What Changed Since Last Prediction?")

        if spx != prev["spx"]:
            st.write("• 📈 **S&P 500 changed** → may affect gold as investors shift between stocks and gold.")

        if uso != prev["uso"]:
            st.write("• 🛢️ **Crude Oil changed** → impacts inflation, influencing gold prices.")

        if slv != prev["slv"]:
            st.write("• 🥈 **Silver changed** → gold and silver often move together.")

        if eurusd != prev["eurusd"]:
            st.write("• 💱 **EUR/USD changed** → affects gold pricing as gold is traded in USD.")

    # Save current inputs
    st.session_state.previous_inputs = {
        "spx": spx,
        "uso": uso,
        "slv": slv,
        "eurusd": eurusd
    }

    # -------------------------------
    # OPTION 2: Simple Insight Text
    # -------------------------------
    st.subheader("🧠 Model Insights")

    if slv > 25 and uso > 50:
        st.info("📌 Higher silver and oil prices often push gold prices upward.")

    elif spx > 4000:
        st.info("📌 Strong stock markets may reduce demand for gold.")

    else:
        st.info("📌 Gold price is influenced by a balance of market indicators.")
