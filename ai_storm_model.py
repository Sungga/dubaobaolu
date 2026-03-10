import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
import lightgbm as lgb
import xgboost as xgb

# =========================
# LOAD DATA
# =========================

def load_data(file):

    df = pd.read_csv(file)

    df["time"] = pd.to_datetime(df["time"])

    df["year"] = df["time"].dt.year
    df["month"] = df["time"].dt.month
    df["day"] = df["time"].dt.day

    return df


# =========================
# EXTREME RAIN DETECTION
# =========================

def detect_extreme_rain(df):

    threshold = df["precipitation_sum (mm)"].quantile(0.95)

    df["extreme_rain"] = (df["precipitation_sum (mm)"] > threshold).astype(int)

    return df


# =========================
# AUTO STORM LABEL
# =========================

def create_storm_label(df):

    cond = (
        (df["precipitation_sum (mm)"] > 100) |
        (df["wind_gusts_10m_max (km/h)"] > 60) |
        (df["surface_pressure_mean (hPa)"] < 1000)
    )

    df["storm"] = cond.astype(int)

    return df


# =========================
# TRAIN MODELS
# =========================

def train_models(df):

    features = [
        "precipitation_sum (mm)",
        "precipitation_hours (h)",
        "wind_speed_10m_max (km/h)",
        "wind_gusts_10m_max (km/h)",
        "surface_pressure_mean (hPa)",
        "month"
    ]

    X = df[features]
    y = df["storm"]

    storm_model = RandomForestClassifier(
        n_estimators=300,
        random_state=42
    )

    storm_model.fit(X, y)

    return storm_model


# =========================
# FORECAST MONTHLY
# =========================

def forecast_next_year(df):

    monthly = df.groupby("month").mean(numeric_only=True)

    result = []

    for m in range(1,13):

        row = monthly.loc[m]

        result.append({
            "month": m,
            "rain": row["precipitation_sum (mm)"],
            "wind": row["wind_speed_10m_max (km/h)"],
            "pressure": row["surface_pressure_mean (hPa)"]
        })

    return pd.DataFrame(result)


# =========================
# STORM PROBABILITY
# =========================

def predict_storm_probability(model, df):

    features = [
        "precipitation_sum (mm)",
        "precipitation_hours (h)",
        "wind_speed_10m_max (km/h)",
        "wind_gusts_10m_max (km/h)",
        "surface_pressure_mean (hPa)",
        "month"
    ]

    X = df[features]

    prob = model.predict_proba(X)[:,1]

    df["storm_probability"] = prob * 100

    return df