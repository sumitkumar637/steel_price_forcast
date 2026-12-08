from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# Streamlit page configuration must be the first Streamlit command.
st.set_page_config(page_title="Steel Price Forecast", layout="wide")

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "app_artifacts"

with open(ARTIFACT_DIR / "metadata.json", "r", encoding="utf-8") as f:
    META = json.load(f)

BASE_FEATURES = META["base_features"]
LAGS = META["lags"]
FEATURE_COLUMNS = META["feature_columns"]
TARGET = META["target"]
MODEL_NAME = META["selected_model"]
MODEL_TYPE = META["model_type"]

@st.cache_resource
def load_bundle():
    if MODEL_TYPE == "lstm":
        from tensorflow.keras.models import load_model
        model = load_model(ARTIFACT_DIR / "final_model.keras")
        x_scaler = joblib.load(ARTIFACT_DIR / "x_scaler.joblib")
        y_scaler = joblib.load(ARTIFACT_DIR / "y_scaler.joblib")
    else:
        model = joblib.load(ARTIFACT_DIR / "final_model.joblib")
        x_scaler = y_scaler = None
    history = pd.read_csv(
        ARTIFACT_DIR / "historical_inputs.csv",
        parse_dates=["observation_date"]
    ).set_index("observation_date")
    return model, x_scaler, y_scaler, history

model, x_scaler, y_scaler, history_data = load_bundle()

def create_features(history):
    row = {}
    for lag in LAGS:
        for col in BASE_FEATURES:
            row[f"{col}_lag{lag}"] = history[col].iloc[-lag]
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)

def predict_one_month(history):
    feature_row = create_features(history)
    if MODEL_TYPE == "lstm":
        n_vars = len(BASE_FEATURES)
        arr = feature_row.to_numpy().reshape(1, len(LAGS), n_vars)
        arr_scaled = x_scaler.transform(arr.reshape(-1, n_vars)).reshape(arr.shape)
        pred_scaled = model.predict(arr_scaled, verbose=0)
        return float(y_scaler.inverse_transform(pred_scaled)[0, 0])
    return float(model.predict(feature_row)[0])

def make_forecast(history, horizon, driver_pct):
    history = history[BASE_FEATURES].copy().sort_index()
    latest = history.iloc[-1]
    dates = pd.date_range(
        history.index[-1] + pd.offsets.MonthBegin(1),
        periods=horizon, freq="MS"
    )
    output = []
    for date in dates:
        predicted = predict_one_month(history)
        new_values = {
            "HRC_Steel_PPI": predicted,
            "Iron_Ore_USD": latest["Iron_Ore_USD"] * (1 + driver_pct["Iron_Ore_USD"] / 100),
            "Coking_Coal_USD": latest["Coking_Coal_USD"] * (1 + driver_pct["Coking_Coal_USD"] / 100),
            "Nat_Gas_USD": latest["Nat_Gas_USD"] * (1 + driver_pct["Nat_Gas_USD"] / 100),
            "INR_USD": latest["INR_USD"] * (1 + driver_pct["INR_USD"] / 100)
        }
        history.loc[date, BASE_FEATURES] = [new_values[c] for c in BASE_FEATURES]
        output.append({"Month": date, "Forecast HRC PPI": predicted})
    return pd.DataFrame(output).set_index("Month")

st.title("Steel Price Forecasting Dashboard")
st.caption("Forecast target: HRC Steel PPI proxy | Model selected using chronological 80/20 test evaluation")

m1, m2, m3 = st.columns(3)
m1.metric("Final selected model", MODEL_NAME)
m2.metric("Test RMSE", f'{META["test_metrics"]["RMSE"]:.3f}')
m3.metric("Test MAPE", f'{META["test_metrics"]["MAPE (%)"]:.2f}%')

st.subheader("Forecast assumptions")
horizon = st.slider("Forecast horizon (months)", min_value=1, max_value=12, value=6)
col1, col2 = st.columns(2)
with col1:
    iron_pct = st.number_input("Iron ore change (%)", value=0.0, step=1.0)
    coal_pct = st.number_input("Coking coal change (%)", value=0.0, step=1.0)
with col2:
    gas_pct = st.number_input("Natural gas change (%)", value=0.0, step=1.0)
    inr_pct = st.number_input("INR/USD change (%)", value=0.0, step=1.0)

if st.button("Generate forecast", type="primary"):
    assumptions = {
        "Iron_Ore_USD": iron_pct,
        "Coking_Coal_USD": coal_pct,
        "Nat_Gas_USD": gas_pct,
        "INR_USD": inr_pct
    }
    result = make_forecast(history_data, horizon, assumptions)
    st.subheader("Forecast results")
    st.dataframe(result.style.format("{:.2f}"), use_container_width=True)
    fig, ax = plt.subplots(figsize=(11, 4))
    recent = history_data[TARGET].tail(36)
    ax.plot(recent.index, recent.values, label="Historical HRC PPI")
    ax.plot(result.index, result["Forecast HRC PPI"], marker="o", label="Forecast")
    ax.set_ylabel("HRC Steel PPI")
    ax.set_title("Historical and forecast HRC PPI")
    ax.legend()
    st.pyplot(fig)
    st.download_button(
        "Download forecast CSV",
        data=result.to_csv().encode("utf-8"),
        file_name="steel_price_forecast.csv",
        mime="text/csv"
    )

with st.expander("Model evaluation and notes"):
    st.write("Test metrics:", META["test_metrics"])
    st.write("Training period:", META["training_data_start"], "to", META["training_data_end"])
    st.write("Latest observed month:", META["last_observed_month"])
    st.info(
        "The target is a US HRC Producer Price Index proxy, not an actual Indian "
        "steel selling price. Forecasts are conditional on the input assumptions."
    )
