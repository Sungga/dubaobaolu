import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from ai_storm_model import *

st.title("🌪 AI Storm Forecast Dashboard")

uploaded = st.file_uploader("Upload Weather Dataset", type=["csv"])

if uploaded:

    df = load_data(uploaded)

    df = detect_extreme_rain(df)

    df = create_storm_label(df)

    model = train_models(df)

    st.success("AI Model trained successfully")

    # ====================
    # Climate trend
    # ====================

    st.subheader("Climate Change Trend")

    yearly = df.groupby("year")["precipitation_sum (mm)"].mean()

    fig, ax = plt.subplots()

    yearly.plot(ax=ax)

    st.pyplot(fig)

    # ====================
    # Storm season detect
    # ====================

    st.subheader("Storm Season Detection")

    storm_month = df.groupby("month")["storm"].mean()

    fig2, ax2 = plt.subplots()

    storm_month.plot(kind="bar", ax=ax2)

    st.pyplot(fig2)

    # ====================
    # Extreme rainfall
    # ====================

    st.subheader("Extreme Rainfall Events")

    extreme = df[df["extreme_rain"]==1]

    st.write("Extreme rain days:", len(extreme))

    # ====================
    # Forecast
    # ====================

    st.subheader("Next Year Forecast")

    forecast = forecast_next_year(df)

    st.dataframe(forecast)

    fig3, ax3 = plt.subplots()

    ax3.plot(forecast["month"], forecast["rain"])

    st.pyplot(fig3)