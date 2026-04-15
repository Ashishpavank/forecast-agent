import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from xgboost import XGBRegressor

# =================================================
# PAGE CONFIG
# =================================================
st.set_page_config(
    page_title="AI Forecasting Agent",
    layout="wide",
    page_icon="📈"
)

# =================================================
# STYLE
# =================================================
st.markdown("""
<style>
.block-container {
    padding-top: 1rem;
    padding-bottom: 2rem;
}
[data-testid="stMetric"] {
    background-color: #111827;
    padding: 12px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

st.title("📈 AI Forecasting Agent")
st.caption("Forecasting • Diagnostics • Manual Mode • Autonomous Agent")

# =================================================
# SIDEBAR
# =================================================
st.sidebar.title("⚙️ Navigation")
st.sidebar.info("Premium Forecast Dashboard")

# =================================================
# HELPERS
# =================================================
def mape(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def create_lag_features(series, lags=[1, 2, 3, 6, 12, 24]):
    df = pd.DataFrame({"y": series})
    for lag in lags:
        df[f"lag_{lag}"] = df["y"].shift(lag)
    return df.dropna()


def detect_frequency(index):
    freq = pd.infer_freq(index)

    if freq is None:
        gap = index.to_series().diff().dropna().dt.days.median()

        if gap <= 1:
            freq = "D"
        elif gap <= 7:
            freq = "W"
        else:
            freq = "ME"

    if "D" in freq:
        return "Daily", "D", 7
    elif "W" in freq:
        return "Weekly", "W", 52
    else:
        return "Monthly", "ME", 12


def inspect_data(ts, target_col):
    return {
        "rows": len(ts),
        "missing": int(ts[target_col].isna().sum()),
        "zeros": int((ts[target_col] == 0).sum()),
        "start": str(ts.index.min().date()),
        "end": str(ts.index.max().date())
    }


def choose_best_model(metrics_df):
    best = metrics_df.sort_values("MAPE").iloc[0]
    return best["Model"], round(best["MAPE"], 2)


def generate_recommendation(ts, forecast):
    recent = ts.tail(3).mean()
    future = np.mean(forecast[:3])

    if future > recent:
        return "📈 Demand increasing. Plan capacity."
    elif future < recent:
        return "📉 Demand softening. Optimize resources."
    else:
        return "⚖️ Stable outlook. Maintain plan."


# =================================================
# SESSION STATE
# =================================================
for key in ["processed", "metrics_df", "predictions"]:
    if key not in st.session_state:
        st.session_state[key] = None

# =================================================
# FILE UPLOAD
# =================================================
st.markdown("## 📂 Upload Data")

uploaded_file = st.file_uploader(
    "Upload CSV or Excel File",
    type=["csv", "xlsx"]
)

if uploaded_file is not None:

    if uploaded_file.name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)

    st.success("File Loaded Successfully")
    st.dataframe(df, use_container_width=True)

    cols = df.columns.tolist()

    date_col = st.selectbox("Select Date Column", cols)
    target_col = st.selectbox("Select Target Column", cols)

    if st.button("Process Data"):
        st.session_state.processed = True

    # =================================================
    # MAIN FLOW
    # =================================================
    if st.session_state.processed:

        try:
            # -----------------------------------------
            # PREPARE DATA
            # -----------------------------------------
            df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
            df = df.dropna(subset=[date_col])

            ts = df[[date_col, target_col]].copy()
            ts[target_col] = pd.to_numeric(ts[target_col], errors="coerce")

            # Missing Values + Outlier Treatment
            series = ts[target_col].dropna()

            Q1 = series.quantile(0.25)
            Q3 = series.quantile(0.75)
            IQR = Q3 - Q1

            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR

            ts[target_col] = ts[target_col].clip(lower, upper)

            med = ts[target_col].median()
            ts[target_col] = ts[target_col].fillna(med)
            ts[target_col] = ts[target_col].replace(0, med)

            ts = ts.sort_values(by=date_col).set_index(date_col)

            # -----------------------------------------
            # DETECT FREQUENCY
            # -----------------------------------------
            freq_label, freq_code, season_period = detect_frequency(ts.index)

            # -----------------------------------------
            # KPI CARDS
            # -----------------------------------------
            st.markdown("---")
            st.markdown("## 📊 Data Overview")

            c1, c2, c3, c4 = st.columns(4)

            c1.metric("Rows", len(ts))
            c2.metric("Start", str(ts.index.min().date()))
            c3.metric("End", str(ts.index.max().date()))
            c4.metric("Frequency", freq_label)

            # -----------------------------------------
            # CLEANED DATA
            # -----------------------------------------
            st.markdown("---")
            st.markdown("## ✅ Cleaned Data")
            st.dataframe(ts, use_container_width=True)

            # -----------------------------------------
            # TIME SERIES PLOT
            # -----------------------------------------
            st.markdown("---")
            st.markdown("## 📈 Time Series Plot")

            fig1 = px.line(
                ts,
                x=ts.index,
                y=target_col
            )
            st.plotly_chart(fig1, use_container_width=True)

            # -----------------------------------------
            # DECOMPOSITION
            # -----------------------------------------
            st.markdown("---")
            st.markdown("## 🧩 Decomposition")

            decomp_type = st.selectbox(
                "Choose Decomposition Type",
                ["additive", "multiplicative"]
            )

            result = seasonal_decompose(
                ts[target_col],
                model=decomp_type,
                period=season_period
            )

            fig2 = result.plot()
            fig2.set_size_inches(12, 8)
            st.pyplot(fig2)

            # -----------------------------------------
            # STATIONARITY
            # -----------------------------------------
            st.markdown("---")
            st.markdown("## 📊 Stationarity Test")

            adf = adfuller(ts[target_col])

            st.write(f"Original p-value: {adf[1]:.4f}")

            stationary = ts[target_col]

            if adf[1] >= 0.05:
                stationary = ts[target_col].diff().dropna()
                st.warning("First differencing applied.")

                adf_after = adfuller(stationary)
                st.write(f"Revised p-value: {adf_after[1]:.4f}")

            else:
                st.success("Series is already stationary.")

            fig_stat = px.line(stationary)
            st.plotly_chart(fig_stat, use_container_width=True)

            # -----------------------------------------
            # ACF / PACF
            # -----------------------------------------
            st.markdown("---")
            st.markdown("## 📉 ACF & PACF")

            fig3, ax = plt.subplots(figsize=(10, 4))
            plot_acf(stationary, ax=ax, lags=30)
            st.pyplot(fig3)

            fig4, ax = plt.subplots(figsize=(10, 4))
            plot_pacf(stationary, ax=ax, lags=30, method="ywm")
            st.pyplot(fig4)

            # -----------------------------------------
            # MODEL TRAINING
            # -----------------------------------------
            st.markdown("---")
            st.markdown("## 🤖 Train Models")

            if st.button("Train Models"):

                data = ts[target_col]

                split = int(len(data) * 0.8)
                train = data[:split]
                test = data[split:]

                metrics = []
                predictions = {}

                # ARIMA
                arima_model = ARIMA(train, order=(1, 1, 1)).fit()
                arima_pred = arima_model.forecast(steps=len(test))

                metrics.append([
                    "ARIMA",
                    mean_absolute_error(test, arima_pred),
                    np.sqrt(mean_squared_error(test, arima_pred)),
                    mape(test, arima_pred)
                ])
                predictions["ARIMA"] = (test, arima_pred)

                # SARIMA
                sarima_model = SARIMAX(
                    train,
                    order=(1, 1, 1),
                    seasonal_order=(1, 1, 1, season_period)
                ).fit(disp=False)

                sarima_pred = sarima_model.forecast(steps=len(test))

                metrics.append([
                    "SARIMA",
                    mean_absolute_error(test, sarima_pred),
                    np.sqrt(mean_squared_error(test, sarima_pred)),
                    mape(test, sarima_pred)
                ])
                predictions["SARIMA"] = (test, sarima_pred)

                # XGBOOST
                xgb_df = create_lag_features(data)
                split_xgb = int(len(xgb_df) * 0.8)

                train_xgb = xgb_df.iloc[:split_xgb]
                test_xgb = xgb_df.iloc[split_xgb:]

                X_train = train_xgb.drop("y", axis=1)
                y_train = train_xgb["y"]

                X_test = test_xgb.drop("y", axis=1)
                y_test = test_xgb["y"]

                xgb_model = XGBRegressor(
                    n_estimators=300,
                    learning_rate=0.05,
                    max_depth=4,
                    objective="reg:squarederror"
                )

                xgb_model.fit(X_train, y_train)
                xgb_pred = xgb_model.predict(X_test)

                metrics.append([
                    "XGBoost",
                    mean_absolute_error(y_test, xgb_pred),
                    np.sqrt(mean_squared_error(y_test, xgb_pred)),
                    mape(y_test, xgb_pred)
                ])

                predictions["XGBoost"] = (
                    y_test,
                    pd.Series(xgb_pred, index=y_test.index)
                )

                st.session_state.metrics_df = pd.DataFrame(
                    metrics,
                    columns=["Model", "MAE", "RMSE", "MAPE"]
                )

                st.session_state.predictions = predictions

            # -----------------------------------------
            # RESULTS
            # -----------------------------------------
            if st.session_state.metrics_df is not None:

                st.markdown("---")
                st.markdown("## 📋 Model Comparison")

                st.dataframe(
                    st.session_state.metrics_df.style.highlight_min(
                        subset=["MAPE"],
                        color="lightgreen"
                    ),
                    use_container_width=True
                )

                # =====================================
                # MANUAL MODEL SELECTION
                # =====================================
                st.markdown("## 🎯 Manual Forecast Mode")

                model_choice = st.selectbox(
                    "Choose Forecast Model",
                    st.session_state.metrics_df["Model"].tolist()
                )

                actual, pred = st.session_state.predictions[model_choice]

                fig5 = go.Figure()

                fig5.add_trace(go.Scatter(
                    x=actual.index,
                    y=actual,
                    mode="lines",
                    name="Actual"
                ))

                fig5.add_trace(go.Scatter(
                    x=pred.index,
                    y=pred,
                    mode="lines",
                    name="Predicted"
                ))

                fig5.update_layout(
                    title=f"{model_choice} - Actual vs Predicted"
                )

                st.plotly_chart(fig5, use_container_width=True)

                # =====================================
                # MANUAL FUTURE FORECAST
                # =====================================
                end_date = st.date_input(
                    "Select Forecast End Date",
                    value=ts.index.max().date(),
                    key="manual_end_date"
                )

                if st.button("Generate Forecast"):

                    full_data = ts[target_col]

                    if model_choice == "ARIMA":
                        model = ARIMA(
                            full_data,
                            order=(1, 1, 1)
                        ).fit()

                        raw_forecast = model.forecast(steps=500)

                    elif model_choice == "SARIMA":
                        model = SARIMAX(
                            full_data,
                            order=(1, 1, 1),
                            seasonal_order=(1, 1, 1, season_period)
                        ).fit(disp=False)

                        raw_forecast = model.forecast(steps=500)

                    else:
                        lags = [1, 2, 3, 6, 12, 24]

                        xgb_df = create_lag_features(full_data, lags)
                        X = xgb_df.drop("y", axis=1)
                        y = xgb_df["y"]

                        model = XGBRegressor(
                            n_estimators=300,
                            learning_rate=0.05,
                            max_depth=4,
                            objective="reg:squarederror"
                        )

                        model.fit(X, y)

                        history = full_data.tolist()
                        preds = []

                        for _ in range(500):
                            row = [history[-lag] for lag in lags]
                            pred_val = model.predict(
                                np.array(row).reshape(1, -1)
                            )[0]

                            preds.append(pred_val)
                            history.append(pred_val)

                        raw_forecast = np.array(preds)

                    future_index = pd.date_range(
                        start=full_data.index[-1],
                        end=end_date,
                        freq=freq_code
                    )[1:]

                    forecast = raw_forecast[:len(future_index)]

                    fig6 = go.Figure()

                    fig6.add_trace(go.Scatter(
                        x=full_data.index,
                        y=full_data,
                        name="Actual"
                    ))

                    fig6.add_trace(go.Scatter(
                        x=future_index,
                        y=forecast,
                        name="Forecast"
                    ))

                    st.plotly_chart(fig6, use_container_width=True)

                    out = pd.DataFrame({
                        "Date": future_index,
                        "Forecast": forecast
                    })

                    st.download_button(
                        "📥 Download Forecast CSV",
                        data=out.to_csv(index=False),
                        file_name=f"{model_choice}_forecast.csv",
                        mime="text/csv"
                    )

                # =====================================
                # AUTONOMOUS AGENT
                # =====================================
                st.markdown("---")
                st.markdown("## 🤖 Autonomous AI Agent")

                agent_end_date = st.date_input(
                    "Agent Forecast End Date",
                    value=ts.index.max().date(),
                    key="agent_end_date"
                )

                if st.button("Run Autonomous Agent"):

                    report = inspect_data(ts, target_col)

                    best_model, best_mape = choose_best_model(
                        st.session_state.metrics_df
                    )

                    full_data = ts[target_col]

                    if best_model == "ARIMA":
                        model = ARIMA(
                            full_data,
                            order=(1, 1, 1)
                        ).fit()

                        raw_forecast = model.forecast(steps=500)

                    elif best_model == "SARIMA":
                        model = SARIMAX(
                            full_data,
                            order=(1, 1, 1),
                            seasonal_order=(1, 1, 1, season_period)
                        ).fit(disp=False)

                        raw_forecast = model.forecast(steps=500)

                    else:
                        lags = [1, 2, 3, 6, 12, 24]

                        xgb_df = create_lag_features(full_data, lags)
                        X = xgb_df.drop("y", axis=1)
                        y = xgb_df["y"]

                        model = XGBRegressor(
                            n_estimators=300,
                            learning_rate=0.05,
                            max_depth=4,
                            objective="reg:squarederror"
                        )

                        model.fit(X, y)

                        history = full_data.tolist()
                        preds = []

                        for _ in range(500):
                            row = [history[-lag] for lag in lags]
                            pred_val = model.predict(
                                np.array(row).reshape(1, -1)
                            )[0]

                            preds.append(pred_val)
                            history.append(pred_val)

                        raw_forecast = np.array(preds)

                    future_index = pd.date_range(
                        start=full_data.index[-1],
                        end=agent_end_date,
                        freq=freq_code
                    )[1:]

                    forecast = raw_forecast[:len(future_index)]

                    recommendation = generate_recommendation(
                        full_data,
                        forecast
                    )

                    st.success("Agent Run Completed")

                    st.write(f"Rows: {report['rows']}")
                    st.write(f"Date Range: {report['start']} to {report['end']}")
                    st.write(f"Best Model: {best_model}")
                    st.write(f"Best MAPE: {best_mape}%")
                    st.write(f"Recommendation: {recommendation}")

                    fig_agent = go.Figure()

                    fig_agent.add_trace(go.Scatter(
                        x=full_data.index,
                        y=full_data,
                        name="Actual"
                    ))

                    fig_agent.add_trace(go.Scatter(
                        x=future_index,
                        y=forecast,
                        name="Agent Forecast"
                    ))

                    st.plotly_chart(fig_agent, use_container_width=True)

        except Exception as e:
            st.error(f"Error: {e}")