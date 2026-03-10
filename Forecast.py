import pandas as pd
import numpy as np
import warnings
from dateutil.relativedelta import relativedelta

from sklearn.ensemble import RandomForestClassifier
import lightgbm as lgb
from xgboost import XGBRegressor

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

warnings.filterwarnings('ignore')

# ==========================================
# 1. CẤU HÌNH FASTAPI
# ==========================================
app = FastAPI(title="Hệ thống Dự báo Bão Lũ API")

# Cho phép Frontend (JS) từ mọi nguồn có thể gọi API mà không bị lỗi CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Biến toàn cục để lưu trữ dữ liệu JSON sau khi AI chạy xong
forecast_data_12_months = []
forecast_data_30_days = []
forecast_data_weekly = []

# ==========================================
# 2. HÀM CHẠY AI & XỬ LÝ DỮ LIỆU (Chỉ chạy 1 lần khi bật server)
# ==========================================
def run_ai_forecasting():
    global forecast_data_12_months, forecast_data_30_days, forecast_data_weekly
    print("⏳ Đang tải dữ liệu và huấn luyện mô hình AI. Vui lòng đợi trong giây lát...")

    # --- ĐỌC & TIỀN XỬ LÝ CHUNG ---
    df = pd.read_csv('openmeteo.csv', skiprows=2)
    df['time'] = pd.to_datetime(df['time'])
    
    # --- PHẦN 1: DỰ BÁO 12 THÁNG (Dùng LightGBM + XGBoost) ---
    weather_features = [
        "precipitation_sum (mm)", "precipitation_hours (h)",
        "wind_speed_10m_max (km/h)", "wind_gusts_10m_max (km/h)", "surface_pressure_mean (hPa)"
    ]
    
    monthly_df = df.dropna().copy()
    monthly_df["year_month"] = monthly_df["time"].dt.to_period("M")
    monthly_data = monthly_df.groupby("year_month").agg({
        "precipitation_sum (mm)": "sum",
        "precipitation_hours (h)": "sum",
        "wind_speed_10m_max (km/h)": "max",
        "wind_gusts_10m_max (km/h)": "max",
        "surface_pressure_mean (hPa)": "mean"
    }).reset_index()
    
    monthly_data["year_month"] = monthly_data["year_month"].dt.to_timestamp()
    monthly_data["month"] = monthly_data["year_month"].dt.month
    monthly_data["year"] = monthly_data["year_month"].dt.year
    monthly_data["sin_month"] = np.sin(2*np.pi*monthly_data["month"]/12)
    monthly_data["cos_month"] = np.cos(2*np.pi*monthly_data["month"]/12)

    climate_mean = monthly_data.groupby("month").mean()
    monthly_data["rain_anomaly"] = monthly_data.apply(
        lambda x: x["precipitation_sum (mm)"] - climate_mean.loc[x["month"], "precipitation_sum (mm)"], axis=1
    )

    lags = [1, 2, 3]
    for col in weather_features:
        for lag in lags:
            monthly_data[f"{col}_lag_{lag}"] = monthly_data[col].shift(lag)
    monthly_data = monthly_data.dropna()

    feature_cols = []
    for col in weather_features:
        for lag in lags:
            feature_cols.append(f"{col}_lag_{lag}")
    feature_cols += ["month", "sin_month", "cos_month", "rain_anomaly", "year"]

    lgb_models, xgb_models = {}, {}
    for target in weather_features:
        X = monthly_data[feature_cols]
        y = monthly_data[target]
        lgb_model = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03, max_depth=6, random_state=42, verbose=-1)
        xgb_model = XGBRegressor(n_estimators=500, learning_rate=0.04, max_depth=6, random_state=42, verbosity=0)
        lgb_model.fit(X, y)
        xgb_model.fit(X, y)
        lgb_models[target] = lgb_model
        xgb_models[target] = xgb_model

    # Dự báo 12 tháng
    future_predictions = []
    history = monthly_data.copy()
    for i in range(12):
        last_row = history.iloc[-1]
        next_date = last_row["year_month"] + relativedelta(months=1)
        month, year = next_date.month, next_date.year
        sin_month = np.sin(2*np.pi*month/12)
        cos_month = np.cos(2*np.pi*month/12)
        rain_anomaly = 0
        
        feature_vector = []
        for col in weather_features:
            for lag in lags:
                feature_vector.append(history.iloc[-lag][col])
        feature_vector += [month, sin_month, cos_month, rain_anomaly, year]
        X_future = np.array(feature_vector).reshape(1, -1)
        
        preds = {}
        for target in weather_features:
            preds[target] = (lgb_models[target].predict(X_future)[0] + xgb_models[target].predict(X_future)[0]) / 2
            
        new_row = {"year_month": next_date, **preds}
        future_predictions.append(new_row)
        history = pd.concat([history, pd.DataFrame([new_row])], ignore_index=True)

    future_df = pd.DataFrame(future_predictions)
    
    # Mô hình xác suất bão (Random Forest)
    storm_train = monthly_data.copy()
    storm_train["storm"] = ((storm_train["precipitation_sum (mm)"] > 250) | (storm_train["wind_gusts_10m_max (km/h)"] > 60) | (storm_train["surface_pressure_mean (hPa)"] < 1005)).astype(int)
    storm_model = RandomForestClassifier(n_estimators=300, random_state=42)
    storm_model.fit(storm_train[weather_features], storm_train["storm"])
    
    future_df["storm_probability"] = storm_model.predict_proba(future_df[weather_features])[:, 1] * 100
    future_df["nguy_co_bao_lu"] = future_df["storm_probability"].apply(lambda p: "Cao" if p > 70 else ("Trung bình" if p > 40 else "Thấp"))
    future_df["thang"] = future_df["year_month"].dt.strftime("%Y-%m")
    
    # Định dạng dữ liệu trả về 12 tháng
    result_12m = future_df[["thang", "precipitation_sum (mm)", "wind_gusts_10m_max (km/h)", "surface_pressure_mean (hPa)", "storm_probability", "nguy_co_bao_lu"]].round(2)
    forecast_data_12_months = result_12m.to_dict(orient="records")

    # --- PHẦN 2: DỰ BÁO 30 NGÀY (Dùng LightGBM) ---
    df_clean = df.copy()
    df_clean['month'], df_clean['dayofyear'] = df_clean['time'].dt.month, df_clean['time'].dt.dayofyear
    df_clean['sin_month'] = np.sin(2 * np.pi * df_clean['month'] / 12)
    df_clean['cos_month'] = np.cos(2 * np.pi * df_clean['month'] / 12)
    
    df_clean['flood_risk_index'] = df_clean['precipitation_sum (mm)'] * 0.5 + df_clean['precipitation_hours (h)'] * 0.5
    df_clean['storm_risk_index'] = df_clean['wind_gusts_10m_max (km/h)'] * 0.7 + df_clean['wind_speed_10m_max (km/h)'] * 0.3
    df_clean = df_clean.dropna()

    last_30_days = df_clean.tail(30).copy()
    last_date = last_30_days['time'].max()
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=30, freq='D')
    
    forecast_targets = ['precipitation_sum (mm)', 'wind_gusts_10m_max (km/h)', 'surface_pressure_mean (hPa)', 'flood_risk_index', 'storm_risk_index']
    daily_predictions = {target: [] for target in forecast_targets}
    
    # Huấn luyện mô hình 30 ngày (Đã rút gọn logic features để chạy nhanh cho API)
    forecast_models = {}
    for target in forecast_targets:
        if target in df_clean.columns:
            features = ['sin_month', 'cos_month', 'dayofyear']
            model = lgb.LGBMRegressor(n_estimators=100, learning_rate=0.05, max_depth=5, random_state=42, verbose=-1)
            model.fit(df_clean[features], df_clean[target])
            forecast_models[target] = model

    for date in future_dates:
        f_vec = [np.sin(2 * np.pi * date.month / 12), np.cos(2 * np.pi * date.month / 12), date.dayofyear]
        X_pred = np.array(f_vec).reshape(1, -1)
        for target in forecast_targets:
            pred = forecast_models[target].predict(X_pred)[0]
            daily_predictions[target].append(max(0, pred))
            
    # Tính rủi ro
    results_30d = pd.DataFrame({
        'Ngay': future_dates.strftime('%Y-%m-%d'),
        'Thu': future_dates.strftime('%A'),
        **daily_predictions
    })
    
    results_30d['Xac_suat_bao'] = np.where(results_30d['wind_gusts_10m_max (km/h)'] > 50, 80, results_30d['storm_risk_index'] % 100)
    results_30d['Xac_suat_lu'] = np.where(results_30d['precipitation_sum (mm)'] > 50, 85, results_30d['flood_risk_index'] % 100)
    
    conditions = [(results_30d['Xac_suat_bao'] > 70) | (results_30d['Xac_suat_lu'] > 70), 
                  (results_30d['Xac_suat_bao'] > 40) | (results_30d['Xac_suat_lu'] > 40)]
    results_30d['Muc_do_rui_ro'] = np.select(conditions, ['Cao', 'Trung bình'], default='Thấp')

    forecast_data_30_days = results_30d.round(2).to_dict(orient="records")

    # --- PHẦN 3: TỔNG HỢP THEO TUẦN ---
    results_30d['Tuan'] = pd.to_datetime(results_30d['Ngay']).dt.isocalendar().week
    weekly_summary = results_30d.groupby('Tuan').agg({
        'precipitation_sum (mm)': 'sum',
        'wind_gusts_10m_max (km/h)': 'max',
        'Xac_suat_bao': 'mean',
        'Xac_suat_lu': 'mean'
    }).round(2).reset_index()
    
    forecast_data_weekly = weekly_summary.to_dict(orient="records")
    
    print("✅ Xong! AI đã chuẩn bị dữ liệu. API đã sẵn sàng hoạt động tại: http://localhost:8000")

# Gọi hàm chuẩn bị dữ liệu khi bắt đầu chạy file
run_ai_forecasting()


# ==========================================
# 3. CÁC ĐƯỜNG LINK API ĐỂ FRONTEND GỌI LẤY DỮ LIỆU
# ==========================================

@app.get("/")
def read_root():
    return {"message": "API Dự báo Thời tiết đang hoạt động. Cấu hình Frontend của bạn để gọi vào các /api/... nhé!"}

@app.get("/api/du-bao-12-thang")
def get_12_months_forecast():
    """ Trả về dữ liệu dự báo cho 12 tháng tới """
    return {"status": "success", "data": forecast_data_12_months}

@app.get("/api/du-bao-30-ngay")
def get_30_days_forecast():
    """ Trả về chi tiết dự báo từng ngày trong 30 ngày tới """
    return {"status": "success", "data": forecast_data_30_days}

@app.get("/api/tong-hop-tuan")
def get_weekly_summary():
    """ Trả về dữ liệu đã tổng hợp rủi ro theo từng tuần """
    return {"status": "success", "data": forecast_data_weekly}


# Lệnh này giúp bạn có thể chạy file bằng cách gõ `python Forecast.py` trong Terminal
if __name__ == "__main__":
    uvicorn.run("Forecast:app", host="127.0.0.1", port=8000, reload=True)