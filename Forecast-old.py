import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, 
                           confusion_matrix, classification_report, mean_squared_error, 
                           mean_absolute_error, r2_score)
import lightgbm as lgb
from dateutil.relativedelta import relativedelta

# Đọc dữ liệu - Bỏ qua dòng header đầu tiên có vấn đề
print("Đang đọc dữ liệu...")
df = pd.read_csv('openmeteo.csv', skiprows=2)

# Kiểm tra dữ liệu
print("=" * 60)
print("THÔNG TIN DỮ LIỆU THỜI TIẾT")
print("=" * 60)
print(f"Số lượng mẫu: {len(df)}")
print(f"Số lượng features: {len(df.columns)}")
print(f"Khoảng thời gian: {df['time'].min()} đến {df['time'].max()}")
print("\nCác cột dữ liệu:")
print(df.columns.tolist())

# Xử lý dữ liệu
print("\n" + "=" * 60)
print("TIỀN XỬ LÝ DỮ LIỆU")
print("=" * 60)

# Chuyển đổi cột time sang datetime
df['time'] = pd.to_datetime(df['time'])

# Tạo các features từ thời gian
df['year'] = df['time'].dt.year
df['month'] = df['time'].dt.month
df['day'] = df['time'].dt.day
df['dayofyear'] = df['time'].dt.dayofyear
df['quarter'] = df['time'].dt.quarter

# Tạo cyclic features cho month
df['sin_month'] = np.sin(2 * np.pi * df['month'] / 12)
df['cos_month'] = np.cos(2 * np.pi * df['month'] / 12)

# Tạo lag features (các giá trị của ngày trước đó)
print("\nTạo lag features...")
lag_days = [1, 2, 3, 5, 7]

# Các chỉ số quan trọng cho dự báo bão lũ
important_features = [
    'precipitation_sum (mm)', 
    'precipitation_hours (h)',
    'wind_speed_10m_max (km/h)',
    'wind_gusts_10m_max (km/h)',
    'pressure_msl_mean (hPa)',
    'relative_humidity_2m_mean (%)',
    'soil_moisture_0_to_7cm_mean (m³/m³)',
    'surface_pressure_mean (hPa)'
]

# Kiểm tra các cột có tồn tại không
existing_features = [f for f in important_features if f in df.columns]
print(f"Các features có sẵn: {existing_features}")

for feature in existing_features:
    for lag in lag_days:
        df[f'{feature}_lag_{lag}'] = df[feature].shift(lag)

# Tạo rolling statistics (trung bình động)
print("Tạo rolling statistics...")
windows = [3, 7, 14]

for feature in existing_features:
    for window in windows:
        df[f'{feature}_rolling_mean_{window}'] = df[feature].rolling(window=window).mean()
        df[f'{feature}_rolling_std_{window}'] = df[feature].rolling(window=window).std()
        df[f'{feature}_rolling_max_{window}'] = df[feature].rolling(window=window).max()

# Tạo các chỉ số tổng hợp
print("Tạo các chỉ số tổng hợp...")
# Chỉ số nguy cơ lũ (dựa trên lượng mưa và độ ẩm đất)
if all(f in df.columns for f in ['precipitation_sum (mm)', 'precipitation_hours (h)', 
                                   'relative_humidity_2m_mean (%)', 'soil_moisture_0_to_7cm_mean (m³/m³)']):
    df['flood_risk_index'] = (
        df['precipitation_sum (mm)'] * 0.4 + 
        df['precipitation_hours (h)'] * 0.2 +
        df['relative_humidity_2m_mean (%)'] * 0.2 +
        df['soil_moisture_0_to_7cm_mean (m³/m³)'] * 100 * 0.2
    )
else:
    df['flood_risk_index'] = df['precipitation_sum (mm)'] * 0.5 + df['precipitation_hours (h)'] * 0.5

# Chỉ số nguy cơ bão (dựa trên gió và áp suất)
if 'pressure_msl_mean (hPa)' in df.columns:
    df['storm_risk_index'] = (
        df['wind_speed_10m_max (km/h)'] * 0.3 +
        df['wind_gusts_10m_max (km/h)'] * 0.4 +
        (1013 - df['pressure_msl_mean (hPa)']) * 0.3  # Áp suất thấp = nguy cơ cao
    )
else:
    df['storm_risk_index'] = df['wind_gusts_10m_max (km/h)'] * 0.7 + df['wind_speed_10m_max (km/h)'] * 0.3

# Tạo biến mục tiêu cho phân loại (có/không bão lũ)
print("Tạo biến mục tiêu cho phân loại...")

# Định nghĩa ngưỡng cho bão
storm_threshold = {
    'wind_gusts_10m_max (km/h)': 50,  # Gió giật > 50 km/h
    'precipitation_sum (mm)': 50,       # Mưa > 50mm
}

# Tạo label: 1 = có bão lũ, 0 = không
df['storm_flood_occurrence'] = (
    ((df['wind_gusts_10m_max (km/h)'] > storm_threshold['wind_gusts_10m_max (km/h)']) | 
     (df['precipitation_sum (mm)'] > storm_threshold['precipitation_sum (mm)']) |
     (df['flood_risk_index'] > df['flood_risk_index'].quantile(0.9)) |
     (df['storm_risk_index'] > df['storm_risk_index'].quantile(0.9)))
).astype(int)

print(f"Số ngày có bão lũ: {df['storm_flood_occurrence'].sum()}")
print(f"Số ngày không có bão lũ: {len(df) - df['storm_flood_occurrence'].sum()}")

# Loại bỏ các giá trị NaN
df_clean = df.dropna()

print(f"\nSố lượng mẫu sau khi xử lý: {len(df_clean)}")

# CHIA DỮ LIỆU THEO THỜI GIAN
print("\n" + "=" * 60)
print("CHIA DỮ LIỆU THEO THỜI GIAN")
print("=" * 60)

# Tạo mask cho từng giai đoạn
train_mask = (df_clean['time'] >= '1970-01-01') & (df_clean['time'] <= '2015-12-31')
validation_mask = (df_clean['time'] >= '2016-01-01') & (df_clean['time'] <= '2024-12-31')
test_mask = (df_clean['time'] >= '2025-01-01') & (df_clean['time'] <= '2025-12-31')

df_train = df_clean[train_mask].copy()
df_validation = df_clean[validation_mask].copy()
df_test = df_clean[test_mask].copy()

print(f"Tập huấn luyện (1970-2015): {len(df_train)} mẫu")
print(f"Tập kiểm tra (2016-2024): {len(df_validation)} mẫu")
print(f"Tập test (2025): {len(df_test)} mẫu")

# CHỌN FEATURES CHO PHÂN LOẠI
classification_features = [
    'precipitation_sum (mm)',
    'precipitation_hours (h)',
    'wind_speed_10m_max (km/h)',
    'wind_gusts_10m_max (km/h)',
    'surface_pressure_mean (hPa)'
]
X_train_cls = df_train[classification_features]
y_train_cls = df_train['storm_flood_occurrence']
X_test_cls = df_test[classification_features]
y_test_cls = df_test['storm_flood_occurrence']

# CHUẨN HÓA DỮ LIỆU
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_cls)
X_test_scaled = scaler.transform(X_test_cls)

# HUẤN LUYỆN MÔ HÌNH PHÂN LOẠI
print("\nHuấn luyện mô hình phân loại...")
log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train_scaled, y_train_cls)
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    random_state=42
)
rf_model.fit(X_train_cls, y_train_cls)

# DỰ ĐOÁN TRÊN TẬP TEST
y_pred_log = log_model.predict(X_test_scaled)
y_pred_rf = rf_model.predict(X_test_cls)

# TÍNH CHỈ SỐ ĐÁNH GIÁ
log_acc = accuracy_score(y_test_cls, y_pred_log)
log_pre = precision_score(y_test_cls, y_pred_log)
log_rec = recall_score(y_test_cls, y_pred_log)
log_f1 = f1_score(y_test_cls, y_pred_log)
rf_acc = accuracy_score(y_test_cls, y_pred_rf)
rf_pre = precision_score(y_test_cls, y_pred_rf)
rf_rec = recall_score(y_test_cls, y_pred_rf)
rf_f1 = f1_score(y_test_cls, y_pred_rf)

# BẢNG SO SÁNH PHÂN LOẠI
classification_results = pd.DataFrame({
    "Model": ["Logistic Regression", "Random Forest"],
    "Accuracy": [log_acc, rf_acc],
    "Precision": [log_pre, rf_pre],
    "Recall": [log_rec, rf_rec],
    "F1 Score": [log_f1, rf_f1]
})
print("\n==============================")
print("SO SÁNH MÔ HÌNH PHÂN LOẠI")
print("==============================")
print(classification_results)

# CHỌN MÔ HÌNH PHÂN LOẠI TỐT NHẤT
best_class_model = classification_results.loc[
    classification_results["F1 Score"].idxmax()
]
print("\nMÔ HÌNH PHÂN LOẠI TỐT NHẤT:")
print(best_class_model["Model"])

# PHẦN HỒI QUY DỰ ĐOÁN CHỈ SỐ THỜI TIẾT
# DỰ BÁO 5 CHỈ SỐ THỜI TIẾT
print("\nĐÁNH GIÁ MÔ HÌNH DỰ BÁO CHỈ SỐ THỜI TIẾT")
weather_targets = [
    'precipitation_sum (mm)',
    'precipitation_hours (h)',
    'wind_speed_10m_max (km/h)',
    'wind_gusts_10m_max (km/h)',
    'surface_pressure_mean (hPa)'
]
results = []
linear_win = 0
lgb_win = 0
for target in weather_targets:
    features = [f for f in weather_targets if f != target]
    X_train_reg = df_train[features]
    y_train_reg = df_train[target]
    X_test_reg = df_test[features]
    y_test_reg = df_test[target]

    # Linear Regression
    lin_model = LinearRegression()
    lin_model.fit(X_train_reg, y_train_reg)
    pred_lin = lin_model.predict(X_test_reg)
    lin_mse = mean_squared_error(y_test_reg, pred_lin)
    lin_mae = mean_absolute_error(y_test_reg, pred_lin)
    lin_r2 = r2_score(y_test_reg, pred_lin)

    # LightGBM
    lgb_model = lgb.LGBMRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=5,
        random_state=42
    )
    lgb_model.fit(X_train_reg, y_train_reg)
    pred_lgb = lgb_model.predict(X_test_reg)
    lgb_mse = mean_squared_error(y_test_reg, pred_lgb)
    lgb_mae = mean_absolute_error(y_test_reg, pred_lgb)
    lgb_r2 = r2_score(y_test_reg, pred_lgb)

    # Xác định mô hình tốt hơn
    if lgb_r2 > lin_r2:
        better = "LightGBM"
        lgb_win += 1
    else:
        better = "Linear Regression"
        linear_win += 1
    results.append([
        target,
        lin_mse, lin_mae, lin_r2,
        lgb_mse, lgb_mae, lgb_r2,
        better
    ])

# TẠO DATAFRAME KẾT QUẢ
comparison_table = pd.DataFrame(results, columns=[
    "Weather Index",
    "Linear_MSE", "Linear_MAE", "Linear_R2",
    "LightGBM_MSE", "LightGBM_MAE", "LightGBM_R2",
    "Better Model"
])

# Tính RMSE từ MSE
comparison_table["Linear_RMSE"] = comparison_table["Linear_MSE"] ** 0.5
comparison_table["LightGBM_RMSE"] = comparison_table["LightGBM_MSE"] ** 0.5


# BẢNG SO SÁNH THEO MSE
mse_table = comparison_table[["Weather Index","Linear_MSE","LightGBM_MSE"]].copy()
mse_table["Better Model"] = mse_table.apply(
    lambda x: "Linear Regression" if x["Linear_MSE"] < x["LightGBM_MSE"] else "LightGBM",
    axis=1
)
print("\n==============================")
print("SO SÁNH THEO MSE")
print("==============================")
print(mse_table)

# BẢNG SO SÁNH THEO MAE
mae_table = comparison_table[["Weather Index","Linear_MAE","LightGBM_MAE"]].copy()
mae_table["Better Model"] = mae_table.apply(
    lambda x: "Linear Regression" if x["Linear_MAE"] < x["LightGBM_MAE"] else "LightGBM",
    axis=1
)
print("\n==============================")
print("SO SÁNH THEO MAE")
print("==============================")
print(mae_table)

# BẢNG SO SÁNH THEO RMSE
rmse_table = comparison_table[["Weather Index","Linear_RMSE","LightGBM_RMSE"]].copy()
rmse_table["Better Model"] = rmse_table.apply(
    lambda x: "Linear Regression" if x["Linear_RMSE"] < x["LightGBM_RMSE"] else "LightGBM",
    axis=1
)
print("\n==============================")
print("SO SÁNH THEO RMSE")
print("==============================")
print(rmse_table)

# BẢNG SO SÁNH THEO R2
r2_table = comparison_table[["Weather Index","Linear_R2","LightGBM_R2"]].copy()
r2_table["Better Model"] = r2_table.apply(
    lambda x: "Linear Regression" if x["Linear_R2"] > x["LightGBM_R2"] else "LightGBM",
    axis=1
)
print("\n==============================")
print("SO SÁNH THEO R2")
print("==============================")
print(r2_table)

# KẾT LUẬN MÔ HÌNH
if lgb_win > linear_win:
    print("\nKẾT LUẬN: LightGBM là mô hình dự báo thời tiết tốt hơn.")
elif linear_win > lgb_win:
    print("\nKẾT LUẬN: Linear Regression là mô hình dự báo thời tiết tốt hơn.")
else:
    print("\nKẾT LUẬN: Hai mô hình có hiệu năng tương đương.")

# KẾT LUẬN CUỐI CÙNG
print("\n" + "="*60)
print("KẾT LUẬN")
print("="*60)
print(f"Mô hình phân loại bão lũ tốt nhất: {best_class_model['Model']}")
if lgb_win > linear_win:
    print("Mô hình dự  bão lũ tốt nhất: LightGBM")
elif linear_win > lgb_win:
    print("Mô hình dự báo bão lũ tốt nhất: Linear Regression")
else:
    print("Hai mô hình có hiệu năng tương đương.")
    
# MA TRẬN TƯƠNG QUAN
plt.figure(figsize=(8,6))
corr = df_clean[classification_features].corr()
sns.heatmap(
    corr,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Ma trận tương quan các chỉ số thời tiết")
plt.show()

# MA TRẬN NHẦM LẪN
cm = confusion_matrix(y_test_cls, y_pred_rf)
plt.figure(figsize=(6,5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Storm/Flood","Storm/Flood"],
    yticklabels=["No Storm/Flood","Storm/Flood"]
)
plt.title("Confusion Matrix - Random Forest")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# FEATURE IMPORTANCE - RANDOM FOREST
importances = rf_model.feature_importances_
feature_imp = pd.DataFrame({
    "Feature": classification_features,
    "Importance": importances
})
feature_imp = feature_imp.sort_values("Importance", ascending=False)
plt.figure(figsize=(8,5))
sns.barplot(
    x="Importance",
    y="Feature",
    data=feature_imp
)
plt.title("Feature Importance - Random Forest")
plt.show()

# DỰ BÁO VS THỰC TẾ - LIGHTGBM
target = 'precipitation_sum (mm)'
features = [f for f in weather_targets if f != target]
X_train_reg = df_train[features]
y_train_reg = df_train[target]
X_test_reg = df_test[features]
y_test_reg = df_test[target]
lgb_model = lgb.LGBMRegressor(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=5,
    random_state=42
)
lgb_model.fit(X_train_reg, y_train_reg)
pred = lgb_model.predict(X_test_reg)
plt.figure(figsize=(10,5))
plt.plot(y_test_reg.values[:100], label="Actual")
plt.plot(pred[:100], label="Predicted")
plt.title("Actual vs Predicted Precipitation (LightGBM)")
plt.legend()
plt.show()

# BIỂU ĐỒ CHUỖI THỜI GIAN
plt.figure(figsize=(12,5))
plt.plot(
    df_test["time"],
    df_test["precipitation_sum (mm)"],
    label="Precipitation Sum"
)
plt.plot(
    df_test["time"],
    df_test["precipitation_hours (h)"],
    label="Precipitation Hours"
)
plt.title("Time Series of Precipitation Indicators")
plt.xlabel("Time")
plt.ylabel("Value")
plt.legend()
plt.show()

# BIỂU ĐỒ CHUỖI THỜI GIAN
plt.figure(figsize=(12,5))
plt.plot(
    df_test["time"],
    df_test["precipitation_sum (mm)"],
    label="Precipitation Sum"
)
plt.plot(
    df_test["time"],
    df_test["precipitation_hours (h)"],
    label="Precipitation Hours"
)
plt.title("Time Series of Precipitation Indicators")
plt.xlabel("Time")
plt.ylabel("Value")
plt.legend()
plt.show()

# PHÂN BỐ NGÀY CÓ BÃO LŨ
plt.figure(figsize=(6,4))
sns.countplot(
    x=df_clean["storm_flood_occurrence"]
)
plt.xticks(
    [0,1],
    ["No Storm/Flood","Storm/Flood"]
)
plt.title("Distribution of Storm/Flood Occurrence")
plt.xlabel("Event")
plt.ylabel("Number of Days")
plt.show()

# IMPORT LIBRARIES
from xgboost import XGBRegressor
import shap

# LOAD DATA
print("Đang đọc dữ liệu...")
df = pd.read_csv("openmeteo.csv", skiprows=2)
df["time"] = pd.to_datetime(df["time"])
print("Khoảng thời gian:", df["time"].min(), "-", df["time"].max())

# TIME FEATURES
df["year"] = df["time"].dt.year
df["month"] = df["time"].dt.month
df["sin_month"] = np.sin(2*np.pi*df["month"]/12)
df["cos_month"] = np.cos(2*np.pi*df["month"]/12)

# WEATHER FEATURES
weather_features = [
    "precipitation_sum (mm)",
    "precipitation_hours (h)",
    "wind_speed_10m_max (km/h)",
    "wind_gusts_10m_max (km/h)",
    "surface_pressure_mean (hPa)"
]
df = df.dropna()

# MONTHLY DATASET
monthly_df = df.copy()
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

# CLIMATE NORMAL
climate_mean = monthly_data.groupby("month").mean()
monthly_data["rain_anomaly"] = monthly_data.apply(
    lambda x: x["precipitation_sum (mm)"] - 
    climate_mean.loc[x["month"], "precipitation_sum (mm)"],
    axis=1
)

# AUTO DETECT STORM SEASON
rain_by_month = monthly_data.groupby("month")["precipitation_sum (mm)"].mean()
threshold = rain_by_month.mean()
storm_months = rain_by_month[rain_by_month > threshold].index.tolist()
print("Mùa bão tự động phát hiện:", storm_months)

# EXTREME RAINFALL DETECTION
extreme_threshold = monthly_data["precipitation_sum (mm)"].quantile(0.95)
monthly_data["extreme_rain"] = monthly_data["precipitation_sum (mm)"] > extreme_threshold
print("Ngưỡng mưa cực đoan:", extreme_threshold)

# LAG FEATURES
lags = [1, 2, 3]
for col in weather_features:
    for lag in lags:
        monthly_data[f"{col}_lag_{lag}"] = monthly_data[col].shift(lag)
monthly_data = monthly_data.dropna()

# TRAIN MODELS
feature_cols = []
for col in weather_features:
    for lag in lags:
        feature_cols.append(f"{col}_lag_{lag}")
feature_cols += ["month", "sin_month", "cos_month", "rain_anomaly", "year"]

lgb_models = {}
xgb_models = {}
for target in weather_features:
    X = monthly_data[feature_cols]
    y = monthly_data[target]
    
    lgb_model = lgb.LGBMRegressor(
        n_estimators=600,
        learning_rate=0.03,
        max_depth=6,
        random_state=42,
        verbose=-1  # Tắt output
    )
    xgb_model = XGBRegressor(
        n_estimators=500,
        learning_rate=0.04,
        max_depth=6,
        random_state=42,
        verbosity=0  # Tắt output
    )
    
    lgb_model.fit(X, y)
    xgb_model.fit(X, y)
    lgb_models[target] = lgb_model
    xgb_models[target] = xgb_model

# FORECAST 12 MONTHS
future_predictions = []
history = monthly_data.copy()

print("\n" + "="*60)
print("DỰ BÁO 12 THÁNG TIẾP THEO (2026)")
print("="*60)

for i in range(12):
    last_row = history.iloc[-1]
    next_date = last_row["year_month"] + relativedelta(months=1)
    month = next_date.month
    year = next_date.year
    sin_month = np.sin(2*np.pi*month/12)
    cos_month = np.cos(2*np.pi*month/12)
    rain_anomaly = 0
    
    # Tạo feature vector
    feature_vector = []
    for col in weather_features:
        for lag in lags:
            feature_vector.append(history.iloc[-lag][col])
    feature_vector += [month, sin_month, cos_month, rain_anomaly, year]
    
    X_future = np.array(feature_vector).reshape(1, -1)
    
    # Dự báo ensemble (trung bình LightGBM và XGBoost)
    preds = {}
    for target in weather_features:
        lgb_pred = lgb_models[target].predict(X_future)[0]
        xgb_pred = xgb_models[target].predict(X_future)[0]
        preds[target] = (lgb_pred + xgb_pred) / 2
    
    new_row = {
        "year_month": next_date,
        "precipitation_sum (mm)": preds["precipitation_sum (mm)"],
        "precipitation_hours (h)": preds["precipitation_hours (h)"],
        "wind_speed_10m_max (km/h)": preds["wind_speed_10m_max (km/h)"],
        "wind_gusts_10m_max (km/h)": preds["wind_gusts_10m_max (km/h)"],
        "surface_pressure_mean (hPa)": preds["surface_pressure_mean (hPa)"]
    }
    
    future_predictions.append(new_row)
    history = pd.concat([history, pd.DataFrame([new_row])], ignore_index=True)

# Tạo DataFrame kết quả
future_df = pd.DataFrame(future_predictions)

# STORM PROBABILITY MODEL
storm_train = monthly_data.copy()
storm_train["storm"] = (
    (storm_train["precipitation_sum (mm)"] > 250) |
    (storm_train["wind_gusts_10m_max (km/h)"] > 60) |
    (storm_train["surface_pressure_mean (hPa)"] < 1005)
).astype(int)

storm_model = RandomForestClassifier(n_estimators=300, random_state=42)
storm_model.fit(storm_train[weather_features], storm_train["storm"])

# Dự báo xác suất bão
prob = storm_model.predict_proba(future_df[weather_features])[:, 1]
future_df["storm_probability (%)"] = prob * 100

def storm_label(p):
    if p > 70:
        return "CAO"
    elif p > 40:
        return "Trung bình"
    else:
        return "Thấp"

future_df["nguy_co_bao_lu"] = future_df["storm_probability (%)"].apply(storm_label)

# Định dạng kết quả
future_df["thang"] = future_df["year_month"].dt.strftime("%Y-%m")
result = future_df[[
    "thang",
    "precipitation_sum (mm)",
    "wind_gusts_10m_max (km/h)",
    "surface_pressure_mean (hPa)",
    "storm_probability (%)",
    "nguy_co_bao_lu"
]].copy()

# Làm tròn số
result["precipitation_sum (mm)"] = result["precipitation_sum (mm)"].round(2)
result["wind_gusts_10m_max (km/h)"] = result["wind_gusts_10m_max (km/h)"].round(2)
result["surface_pressure_mean (hPa)"] = result["surface_pressure_mean (hPa)"].round(2)
result["storm_probability (%)"] = result["storm_probability (%)"].round(2)

# CẤU HÌNH HIỂN THỊ ĐẦY ĐỦ
print("\n" + "="*60)
print("KẾT QUẢ DỰ BÁO 12 THÁNG (2026)")
print("="*60)

# Cấu hình pandas để hiển thị đầy đủ
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', None)
pd.set_option('display.expand_frame_repr', False)
pd.set_option('display.float_format', '{:.2f}'.format)

print(result.to_string(index=False))

# HIỂN THỊ DƯỚI DẠNG BẢNG ĐẸP
print("\n" + "="*60)
print("BẢNG DỰ BÁO CHI TIẾT (FORMAT ĐẸP)")
print("="*60)

print(f"{'Tháng':<12} {'Lượng mưa (mm)':<18} {'Gió giật (km/h)':<18} {'Áp suất (hPa)':<18} {'Xác suất bão (%)':<18} {'Dự báo'}")
print("-" * 110)

for idx, row in result.iterrows():
    print(f"{row['thang']:<12} {row['precipitation_sum (mm)']:<18.2f} {row['wind_gusts_10m_max (km/h)']:<18.2f} "
          f"{row['surface_pressure_mean (hPa)']:<18.2f} {row['storm_probability (%)']:<18.2f} {row['nguy_co_bao_lu']}")

# THỐNG KÊ THEO MÙA
print("\n" + "="*60)
print("THỐNG KÊ THEO MÙA NĂM 2026")
print("="*60)

# Phân loại mùa
def get_season(month):
    if month in [12, 1, 2]:
        return "Mùa đông"
    elif month in [3, 4, 5]:
        return "Mùa xuân"
    elif month in [6, 7, 8]:
        return "Mùa hè"
    else:
        return "Mùa thu"

result['thang_so'] = pd.to_datetime(result['thang']).dt.month
result['mua'] = result['thang_so'].apply(get_season)

seasonal_stats = result.groupby('mua').agg({
    'precipitation_sum (mm)': ['sum', 'mean', 'max'],
    'wind_gusts_10m_max (km/h)': ['max', 'mean'],
    'storm_probability (%)': ['mean', 'max'],
    'thang': 'count'
}).round(2)

seasonal_stats.columns = ['Tổng mưa (mm)', 'Mưa TB (mm)', 'Mưa max (mm)',
                          'Gió max (km/h)', 'Gió TB (km/h)',
                          'XS bão TB (%)', 'XS bão max (%)',
                          'Số tháng']
print(seasonal_stats)

# CẢNH BÁO MÙA BÃO
print("\n" + "="*60)
print("CẢNH BÁO MÙA BÃO NĂM 2026")
print("="*60)

high_risk_months = result[result['storm_probability (%)'] > 70]
if len(high_risk_months) > 0:
    print(f"Các tháng có nguy cơ bão rất cao:")
    for _, row in high_risk_months.iterrows():
        print(f"   - {row['thang']}: {row['storm_probability (%)']:.1f}% - {row['nguy_co_bao_lu']}")
else:
    print("✅ Không có tháng nào có nguy cơ bão rất cao")

medium_risk_months = result[(result['storm_probability (%)'] > 40) & (result['storm_probability (%)'] <= 70)]
if len(medium_risk_months) > 0:
    print(f"\nCác tháng có nguy cơ bão trung bình:")
    for _, row in medium_risk_months.iterrows():
        print(f"   - {row['thang']}: {row['storm_probability (%)']:.1f}%")

# VẼ BIỂU ĐỒ
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# Biểu đồ 1: Lượng mưa theo tháng
ax1 = axes[0, 0]
months = result['thang']
ax1.bar(months, result['precipitation_sum (mm)'], color='skyblue')
ax1.set_xlabel('Tháng')
ax1.set_ylabel('Lượng mưa (mm)')
ax1.set_title('Dự báo lượng mưa năm 2026')
ax1.tick_params(axis='x', rotation=45)

# Biểu đồ 2: Tốc độ gió theo tháng
ax2 = axes[0, 1]
ax2.bar(months, result['wind_gusts_10m_max (km/h)'], color='lightgreen')
ax2.set_xlabel('Tháng')
ax2.set_ylabel('Tốc độ gió giật (km/h)')
ax2.set_title('Dự báo tốc độ gió năm 2026')
ax2.tick_params(axis='x', rotation=45)
ax2.axhline(y=50, color='red', linestyle='--', label='Ngưỡng bão (50 km/h)')
ax2.legend()

# Biểu đồ 3: Xác suất bão
ax3 = axes[1, 0]
colors = ['red' if x > 70 else 'orange' if x > 40 else 'green' for x in result['storm_probability (%)']]
ax3.bar(months, result['storm_probability (%)'], color=colors)
ax3.set_xlabel('Tháng')
ax3.set_ylabel('Xác suất bão (%)')
ax3.set_title('Dự báo xác suất bão năm 2026')
ax3.tick_params(axis='x', rotation=45)
ax3.axhline(y=40, color='orange', linestyle='--', alpha=0.5)
ax3.axhline(y=70, color='red', linestyle='--', alpha=0.5)

# Biểu đồ 4: Áp suất
ax4 = axes[1, 1]
ax4.plot(months, result['surface_pressure_mean (hPa)'], marker='o', color='purple')
ax4.set_xlabel('Tháng')
ax4.set_ylabel('Áp suất (hPa)')
ax4.set_title('Dự báo áp suất năm 2026')
ax4.tick_params(axis='x', rotation=45)
ax4.axhline(y=1000, color='red', linestyle='--', label='Áp suất thấp')
ax4.axhline(y=1013, color='blue', linestyle='--', label='Áp suất TB')
ax4.legend()

plt.tight_layout()
plt.show()

# LƯU KẾT QUẢ
result.to_csv('du_bao_12_thang_2026.csv', index=False, encoding='utf-8-sig')
print("\n✅ Đã lưu kết quả vào file: du_bao_12_thang_2026.csv")

# TẠO FILE HTML
html_content = f"""
<html>
<head>
    <title>Dự báo thời tiết 12 tháng năm 2026</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 30px; }}
        h1 {{ color: #2c3e50; }}
        h2 {{ color: #34495e; }}
        table {{ border-collapse: collapse; width: 100%; }}
        th {{ background-color: #3498db; color: white; padding: 12px; }}
        td {{ padding: 10px; text-align: center; border-bottom: 1px solid #ddd; }}
        tr:hover {{ background-color: #f5f5f5; }}
        .very-high {{ background-color: #ffcccc; }}
        .medium {{ background-color: #ffffcc; }}
        .low {{ background-color: #ccffcc; }}
    </style>
</head>
<body>
    <h1>📊 DỰ BÁO THỜI TIẾT 12 THÁNG NĂM 2026</h1>
    <p>Dự báo được thực hiện bằng mô hình Ensemble (LightGBM + XGBoost)</p>
    
    <h2>Bảng dự báo chi tiết</h2>
    {result.to_html(classes='table table-striped', index=False)}
    
    <h2>Thống kê theo mùa</h2>
    {seasonal_stats.to_html()}
</body>
</html>
"""

with open('du_bao_12_thang_2026.html', 'w', encoding='utf-8') as f:
    f.write(html_content)

print("✅ Đã lưu file HTML: du_bao_12_thang_2026.html")

# CLIMATE CHANGE TREND
rain_year = df.groupby(df["time"].dt.year)["precipitation_sum (mm)"].sum()
plt.figure(figsize=(10,5))
plt.plot(rain_year.index,rain_year.values)
plt.title("Climate Change Rainfall Trend 1970-2025")
plt.xlabel("Year")
plt.ylabel("Total Rainfall")
plt.show()

# FEATURE IMPORTANCE
importances = lgb_models["precipitation_sum (mm)"].feature_importances_
importance_df = pd.DataFrame({
"Feature":feature_cols,
"Importance":importances
}).sort_values("Importance",ascending=False)
plt.figure(figsize=(8,5))
sns.barplot(x="Importance",y="Feature",data=importance_df)
plt.title("Feature Importance LightGBM")
plt.show()

# SHAP EXPLAIN AI
explainer = shap.TreeExplainer(
lgb_models["precipitation_sum (mm)"]
)
shap_values = explainer.shap_values(
monthly_data[feature_cols]
)
shap.summary_plot(
shap_values,
monthly_data[feature_cols]
)

# FORECAST VISUALIZATION
for col in weather_features:
    plt.figure(figsize=(10,4))
    plt.plot(
        future_df["thang"],
        future_df[col],
        marker="o"
    )
    plt.xticks(rotation=45)
    plt.title(f"Dự báo {col} 12 tháng tới")
    plt.ylabel(col)
    plt.show()
    
# DỰ BÁO 30 NGÀY TIẾP THEO (ĐÃ SỬA LỖI)
print("\n" + "="*60)
print("DỰ BÁO CHI TIẾT 30 NGÀY TIẾP THEO")
print("="*60)

# Lấy dữ liệu 30 ngày gần nhất để làm base cho dự báo
last_30_days = df_clean.tail(30).copy()
last_date = last_30_days['time'].max()

# Tạo DataFrame cho 30 ngày tiếp theo
future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=30, freq='D')
future_df_daily = pd.DataFrame({'time': future_dates})

# Thêm các features thời gian
future_df_daily['year'] = future_df_daily['time'].dt.year
future_df_daily['month'] = future_df_daily['time'].dt.month
future_df_daily['day'] = future_df_daily['time'].dt.day
future_df_daily['dayofyear'] = future_df_daily['time'].dt.dayofyear
future_df_daily['sin_month'] = np.sin(2 * np.pi * future_df_daily['month'] / 12)
future_df_daily['cos_month'] = np.cos(2 * np.pi * future_df_daily['month'] / 12)

# Chuẩn bị dữ liệu lịch sử để tạo lag features
historical_data = df_clean.copy()

# DỰ BÁO CHO TỪNG NGÀY
print("\nĐang dự báo cho 30 ngày tiếp theo...")

# Danh sách các chỉ số cần dự báo
forecast_targets = [
    'precipitation_sum (mm)',
    'precipitation_hours (h)',
    'wind_speed_10m_max (km/h)',
    'wind_gusts_10m_max (km/h)',
    'surface_pressure_mean (hPa)',
    'flood_risk_index',
    'storm_risk_index'
]

# Dictionary để lưu kết quả dự báo
daily_predictions = {target: [] for target in forecast_targets}
daily_predictions['storm_probability'] = []
daily_predictions['flood_probability'] = []
daily_predictions['risk_level'] = []

# Tạo mô hình dự báo cho từng chỉ số
forecast_models = {}

for target in forecast_targets:
    if target in df_clean.columns:
        # Chọn features cho dự báo
        feature_cols = []
        
        # Time features
        time_features = ['sin_month', 'cos_month', 'dayofyear']
        feature_cols.extend([f for f in time_features if f in df_clean.columns])
        
        # Lag features của target
        for lag in [1, 2, 3, 7]:
            lag_col = f'{target}_lag_{lag}'
            if lag_col in df_clean.columns:
                feature_cols.append(lag_col)
        
        # Rolling statistics
        for window in [3, 7]:
            for stat in ['mean', 'max']:
                roll_col = f'{target}_rolling_{stat}_{window}'
                if roll_col in df_clean.columns:
                    feature_cols.append(roll_col)
        
        # Thêm các chỉ số liên quan
        related_features = {
            'precipitation_sum (mm)': ['precipitation_hours (h)', 'relative_humidity_2m_mean (%)'],
            'wind_gusts_10m_max (km/h)': ['wind_speed_10m_max (km/h)', 'pressure_msl_mean (hPa)'],
            'surface_pressure_mean (hPa)': ['pressure_msl_mean (hPa)', 'temperature_2m_mean (°C)']
        }
        
        if target in related_features:
            for feat in related_features[target]:
                if feat in df_clean.columns:
                    feature_cols.append(feat)
        
        # Loại bỏ duplicates
        feature_cols = list(set(feature_cols))
        
        # Chỉ giữ các features tồn tại
        available_features = [f for f in feature_cols if f in df_clean.columns]
        
        if len(available_features) > 0:
            # Huấn luyện mô hình
            X_train = df_clean[available_features].fillna(method='ffill').fillna(method='bfill')
            y_train = df_clean[target].fillna(method='ffill').fillna(method='bfill')
            
            model = lgb.LGBMRegressor(
                n_estimators=300,
                learning_rate=0.03,
                max_depth=5,
                random_state=42,
                verbose=-1
            )
            model.fit(X_train, y_train)
            forecast_models[target] = {
                'model': model,
                'features': available_features
            }

# Dự báo từng ngày
current_data = historical_data.copy()

for i, future_date in enumerate(future_dates):
    daily_pred = {}
    
    for target in forecast_targets:
        if target in forecast_models:
            model_info = forecast_models[target]
            
            # Tạo feature vector cho ngày cần dự báo
            feature_vector = []
            
            for feat in model_info['features']:
                if feat in ['sin_month', 'cos_month', 'dayofyear']:
                    # Time features
                    if feat == 'sin_month':
                        val = np.sin(2 * np.pi * future_date.month / 12)
                    elif feat == 'cos_month':
                        val = np.cos(2 * np.pi * future_date.month / 12)
                    elif feat == 'dayofyear':
                        val = future_date.dayofyear
                
                elif 'lag_' in feat:
                    # Lag features - lấy từ dữ liệu lịch sử
                    try:
                        lag = int(feat.split('_lag_')[1])
                        val = current_data[target].iloc[-lag] if len(current_data) >= lag else current_data[target].mean()
                    except:
                        val = current_data[target].mean() if target in current_data.columns else 0
                
                elif 'rolling' in feat:
                    # Rolling statistics - SỬA LỖI Ở ĐÂY
                    try:
                        # Format: feature_rolling_stat_window
                        parts = feat.split('_')
                        # Tìm vị trí của 'rolling' và lấy window ở cuối
                        rolling_idx = parts.index('rolling')
                        window = int(parts[-1])  # Lấy phần tử cuối cùng là window
                        stat = parts[rolling_idx + 1]  # 'mean' hoặc 'max'
                        
                        if len(current_data) >= window:
                            if stat == 'mean':
                                val = current_data[target].iloc[-window:].mean()
                            else:  # max
                                val = current_data[target].iloc[-window:].max()
                        else:
                            val = current_data[target].mean()
                    except:
                        val = current_data[target].mean() if target in current_data.columns else 0
                
                else:
                    # Các features khác - lấy giá trị gần nhất
                    if feat in current_data.columns:
                        val = current_data[feat].iloc[-1]
                    else:
                        val = 0
                
                feature_vector.append(val)
            
            # Dự báo
            X_pred = np.array(feature_vector).reshape(1, -1)
            pred = model_info['model'].predict(X_pred)[0]
            daily_pred[target] = max(0, pred)  # Đảm bảo không âm
        else:
            daily_pred[target] = 0
    
    # Tính xác suất bão/lũ
    # Dựa trên ngưỡng và điều kiện thực tế
    storm_conditions = [
        daily_pred.get('wind_gusts_10m_max (km/h)', 0) > 50,
        daily_pred.get('precipitation_sum (mm)', 0) > 50,
        daily_pred.get('surface_pressure_mean (hPa)', 1013) < 1005,
        daily_pred.get('storm_risk_index', 0) > 50
    ]
    
    flood_conditions = [
        daily_pred.get('precipitation_sum (mm)', 0) > 40,
        daily_pred.get('precipitation_hours (h)', 0) > 10,
        daily_pred.get('flood_risk_index', 0) > 60
    ]
    
    storm_prob = (sum(storm_conditions) / len(storm_conditions)) * 100
    flood_prob = (sum(flood_conditions) / len(flood_conditions)) * 100
    
    # Xác định mức độ rủi ro tổng thể
    max_risk = max(storm_prob, flood_prob)
    if max_risk >= 70:
        risk_level = "Rất cao"
    elif max_risk >= 50:
        risk_level = "Cao"
    elif max_risk >= 30:
        risk_level = "Trung bình"
    else:
        risk_level = "Thấp"
    
    # Lưu kết quả
    for target in forecast_targets:
        daily_predictions[target].append(daily_pred.get(target, 0))
    
    daily_predictions['storm_probability'].append(storm_prob)
    daily_predictions['flood_probability'].append(flood_prob)
    daily_predictions['risk_level'].append(risk_level)
    
    # Cập nhật current data cho lần dự báo tiếp theo
    new_row = {'time': future_date}
    for target in forecast_targets:
        new_row[target] = daily_pred.get(target, 0)
    
    current_data = pd.concat([current_data, pd.DataFrame([new_row])], ignore_index=True)

# Tạo DataFrame kết quả
results_df = pd.DataFrame({
    'Ngày': future_dates.strftime('%Y-%m-%d'),
    'Thứ': future_dates.strftime('%A'),
    **{target: daily_predictions[target] for target in forecast_targets if target in daily_predictions},
    'Xác suất bão (%)': daily_predictions['storm_probability'],
    'Xác suất lũ (%)': daily_predictions['flood_probability'],
    'Mức độ rủi ro': daily_predictions['risk_level']
})

# Làm tròn số
for col in forecast_targets + ['Xác suất bão (%)', 'Xác suất lũ (%)']:
    if col in results_df.columns:
        results_df[col] = results_df[col].round(2)

# HIỂN THỊ KẾT QUẢ
print("\n" + "="*60)
print("BẢNG DỰ BÁO CHI TIẾT 30 NGÀY")
print("="*60)
pd.set_option('display.max_rows', 30)
pd.set_option('display.width', 200)
print(results_df.to_string(index=False))

# THỐNG KÊ DỰ BÁO
print("\n" + "="*60)
print("THỐNG KÊ DỰ BÁO 30 NGÀY")
print("="*60)

# Số ngày có rủi ro cao
high_risk_days = len(results_df[results_df['Mức độ rủi ro'].isin(['Cao', 'Rất cao'])])
print(f"Số ngày có rủi ro cao/rất cao: {high_risk_days}/30 ngày")

# Ngày có rủi ro cao nhất
if len(results_df) > 0:
    max_risk_idx = (results_df['Xác suất bão (%)'] + results_df['Xác suất lũ (%)']).idxmax()
    print(f"\nNgày có rủi ro cao nhất: {results_df.loc[max_risk_idx, 'Ngày']} ({results_df.loc[max_risk_idx, 'Thứ']})")
    print(f"  - Xác suất bão: {results_df.loc[max_risk_idx, 'Xác suất bão (%)']}%")
    print(f"  - Xác suất lũ: {results_df.loc[max_risk_idx, 'Xác suất lũ (%)']}%")
    print(f"  - Lượng mưa: {results_df.loc[max_risk_idx, 'precipitation_sum (mm)']} mm")
    print(f"  - Gió giật: {results_df.loc[max_risk_idx, 'wind_gusts_10m_max (km/h)']} km/h")

    # Dự báo lượng mưa
    print(f"\nTổng lượng mưa dự báo: {results_df['precipitation_sum (mm)'].sum():.2f} mm")
    print(f"Lượng mưa trung bình/ngày: {results_df['precipitation_sum (mm)'].mean():.2f} mm")
    print(f"Lượng mưa cao nhất: {results_df['precipitation_sum (mm)'].max():.2f} mm")

    # Dự báo gió
    print(f"\nTốc độ gió giật trung bình: {results_df['wind_gusts_10m_max (km/h)'].mean():.2f} km/h")
    print(f"Tốc độ gió giật cao nhất: {results_df['wind_gusts_10m_max (km/h)'].max():.2f} km/h")

# XUẤT KẾT QUẢ RA FILE
print("\n" + "="*60)
print("XUẤT KẾT QUẢ DỰ BÁO")
print("="*60)

# Lưu kết quả chi tiết
results_df.to_csv('du_bao_30_ngay.csv', index=False, encoding='utf-8-sig')
print("Đã lưu kết quả dự báo vào file: du_bao_30_ngay.csv")

# Tạo bảng tổng hợp theo tuần (ĐÃ SỬA LỖI HIỂN THỊ)
print("\n" + "="*60)
print("TỔNG HỢP DỰ BÁO THEO TUẦN")
print("="*60)

# Tạo cột tuần
results_df['Tuần'] = pd.to_datetime(results_df['Ngày']).dt.isocalendar().week

# Tạo bảng tổng hợp
weekly_summary = results_df.groupby('Tuần').agg({
    'precipitation_sum (mm)': ['sum', 'mean', 'max'],
    'wind_gusts_10m_max (km/h)': ['max', 'mean'],
    'Xác suất bão (%)': 'mean',
    'Xác suất lũ (%)': 'mean'
}).round(2)

# Đặt tên cột
weekly_summary.columns = ['Tổng mưa (mm)', 'Mưa TB (mm)', 'Mưa max (mm)', 
                          'Gió giật max (km/h)', 'Gió giật TB (km/h)',
                          'XS bão TB (%)', 'XS lũ TB (%)']

# CẤU HÌNH HIỂN THỊ ĐẦY ĐỦ
print("\n" + "-"*60)
print("BẢNG TỔNG HỢP THEO TUẦN (ĐẦY ĐỦ)")
print("-"*60)

# Tạm thời tắt chế độ rút gọn của pandas
with pd.option_context('display.max_rows', None, 'display.max_columns', None, 'display.width', None, 'display.max_colwidth', None):
    print(weekly_summary)

# Hoặc hiển thị theo cách format đẹp hơn
print("\n" + "-"*60)
print("BẢNG TỔNG HỢP THEO TUẦN (FORMAT ĐẸP)")
print("-"*60)

# Format bảng đẹp hơn
print(f"{'Tuần':<6} {'Tổng mưa':<12} {'Mưa TB':<12} {'Mưa max':<12} {'Gió max':<12} {'Gió TB':<12} {'XS bão':<12} {'XS lũ':<12}")
print(f"{'':<6} {'(mm)':<12} {'(mm)':<12} {'(mm)':<12} {'(km/h)':<12} {'(km/h)':<12} {'(%)':<12} {'(%)':<12}")
print("-" * 90)

for week in weekly_summary.index:
    row = weekly_summary.loc[week]
    print(f"{week:<6} {row['Tổng mưa (mm)']:<12} {row['Mưa TB (mm)']:<12} {row['Mưa max (mm)']:<12} "
          f"{row['Gió giật max (km/h)']:<12} {row['Gió giật TB (km/h)']:<12} "
          f"{row['XS bão TB (%)']:<12} {row['XS lũ TB (%)']:<12}")

# HIỂN THỊ CHI TIẾT TỪNG TUẦN
print("\n" + "="*60)
print("CHI TIẾT DỰ BÁO THEO TỪNG TUẦN")
print("="*60)

for week in sorted(results_df['Tuần'].unique()):
    week_data = results_df[results_df['Tuần'] == week]
    
    print(f"\n📅 TUẦN {week} ({len(week_data)} ngày: {week_data['Ngày'].iloc[0]} đến {week_data['Ngày'].iloc[-1]})")
    print("-" * 80)
    
    # Thống kê trong tuần
    total_rain = week_data['precipitation_sum (mm)'].sum()
    max_rain = week_data['precipitation_sum (mm)'].max()
    max_rain_day = week_data.loc[week_data['precipitation_sum (mm)'].idxmax(), 'Ngày'] if max_rain > 0 else "Không có"
    
    max_wind = week_data['wind_gusts_10m_max (km/h)'].max()
    max_wind_day = week_data.loc[week_data['wind_gusts_10m_max (km/h)'].idxmax(), 'Ngày'] if max_wind > 0 else "Không có"
    
    avg_storm_prob = week_data['Xác suất bão (%)'].mean()
    avg_flood_prob = week_data['Xác suất lũ (%)'].mean()
    
    high_risk_days_week = len(week_data[week_data['Mức độ rủi ro'].isin(['Cao', 'Rất cao'])])
    
    print(f"  🌧️  Tổng lượng mưa: {total_rain:.2f} mm")
    print(f"  💧  Mưa lớn nhất: {max_rain:.2f} mm (ngày {max_rain_day})")
    print(f"  💨  Gió giật mạnh nhất: {max_wind:.2f} km/h (ngày {max_wind_day})")
    print(f"  🌪️  Xác suất bão trung bình: {avg_storm_prob:.1f}%")
    print(f"  🌊  Xác suất lũ trung bình: {avg_flood_prob:.1f}%")
    print(f"  ⚠️  Số ngày rủi ro cao: {high_risk_days_week}/{len(week_data)} ngày")
    
    # Danh sách ngày có rủi ro trong tuần
    risk_days = week_data[week_data['Mức độ rủi ro'].isin(['Cao', 'Rất cao'])]
    if len(risk_days) > 0:
        print(f"  📋  Ngày cần chú ý:")
        for _, day in risk_days.iterrows():
            print(f"     • {day['Ngày']} ({day['Thứ']}): {day['Mức độ rủi ro']} "
                  f"(Mưa: {day['precipitation_sum (mm)']}mm, Gió: {day['wind_gusts_10m_max (km/h)']}km/h)")

# TẠO BẢNG TỔNG HỢP DẠNG HTML (ĐẸP HƠN)
print("\n" + "="*60)
print("TẠO FILE HTML TỔNG HỢP")
print("="*60)

# Tạo DataFrame tổng hợp đẹp
summary_detailed = pd.DataFrame()

for week in sorted(results_df['Tuần'].unique()):
    week_data = results_df[results_df['Tuần'] == week]
    
    summary_detailed.loc[week, 'Số ngày'] = len(week_data)
    summary_detailed.loc[week, 'Từ ngày'] = week_data['Ngày'].iloc[0]
    summary_detailed.loc[week, 'Đến ngày'] = week_data['Ngày'].iloc[-1]
    summary_detailed.loc[week, 'Tổng mưa (mm)'] = week_data['precipitation_sum (mm)'].sum()
    summary_detailed.loc[week, 'Mưa TB (mm)'] = week_data['precipitation_sum (mm)'].mean()
    summary_detailed.loc[week, 'Mưa max (mm)'] = week_data['precipitation_sum (mm)'].max()
    summary_detailed.loc[week, 'Gió max (km/h)'] = week_data['wind_gusts_10m_max (km/h)'].max()
    summary_detailed.loc[week, 'Gió TB (km/h)'] = week_data['wind_gusts_10m_max (km/h)'].mean()
    summary_detailed.loc[week, 'XS bão TB (%)'] = week_data['Xác suất bão (%)'].mean()
    summary_detailed.loc[week, 'XS lũ TB (%)'] = week_data['Xác suất lũ (%)'].mean()
    summary_detailed.loc[week, 'Số ngày rủi ro cao'] = len(week_data[week_data['Mức độ rủi ro'].isin(['Cao', 'Rất cao'])])

# Làm tròn số
for col in summary_detailed.columns:
    if col not in ['Từ ngày', 'Đến ngày', 'Số ngày', 'Số ngày rủi ro cao']:
        summary_detailed[col] = summary_detailed[col].round(2)

# Lưu file HTML
html_content = f"""
<html>
<head>
    <title>Dự báo thời tiết 30 ngày - Tổng hợp theo tuần</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; }}
        h1 {{ color: #2c3e50; }}
        h2 {{ color: #34495e; margin-top: 30px; }}
        table {{ border-collapse: collapse; width: 100%; margin-bottom: 20px; }}
        th {{ background-color: #3498db; color: white; padding: 10px; }}
        td {{ padding: 8px; text-align: center; border-bottom: 1px solid #ddd; }}
        tr:hover {{ background-color: #f5f5f5; }}
        .high-risk {{ background-color: #ffcccc; }}
        .medium-risk {{ background-color: #ffffcc; }}
        .low-risk {{ background-color: #ccffcc; }}
    </style>
</head>
<body>
    <h1>📊 DỰ BÁO THỜI TIẾT 30 NGÀY - TỔNG HỢP THEO TUẦN</h1>
    <p>Khoảng thời gian: {results_df['Ngày'].iloc[0]} đến {results_df['Ngày'].iloc[-1]}</p>
    
    <h2>📈 BẢNG TỔNG HỢP THEO TUẦN</h2>
    {summary_detailed.to_html()}
    
    <h2>📋 CHI TIẾT TỪNG TUẦN</h2>
"""

for week in sorted(results_df['Tuần'].unique()):
    week_data = results_df[results_df['Tuần'] == week]
    html_content += f"""
    <h3>Tuần {week} ({week_data['Ngày'].iloc[0]} đến {week_data['Ngày'].iloc[-1]})</h3>
    {week_data.to_html()}
    """

html_content += """
</body>
</html>
"""

with open('du_bao_30_ngay_summary.html', 'w', encoding='utf-8') as f:
    f.write(html_content)

print("Đã lưu file HTML: du_bao_30_ngay_summary.html")

# TẠO BIỂU ĐỒ THEO TUẦN
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# Biểu đồ 1: Tổng lượng mưa theo tuần
ax1 = axes[0, 0]
weeks = summary_detailed.index
ax1.bar(weeks, summary_detailed['Tổng mưa (mm)'], color='skyblue')
ax1.set_xlabel('Tuần')
ax1.set_ylabel('Tổng lượng mưa (mm)')
ax1.set_title('Tổng lượng mưa theo tuần')
for i, v in enumerate(summary_detailed['Tổng mưa (mm)']):
    ax1.text(weeks[i], v + 0.5, str(v), ha='center')

# Biểu đồ 2: Tốc độ gió max theo tuần
ax2 = axes[0, 1]
ax2.bar(weeks, summary_detailed['Gió max (km/h)'], color='lightgreen')
ax2.set_xlabel('Tuần')
ax2.set_ylabel('Tốc độ gió max (km/h)')
ax2.set_title('Tốc độ gió lớn nhất theo tuần')
for i, v in enumerate(summary_detailed['Gió max (km/h)']):
    ax2.text(weeks[i], v + 0.5, str(v), ha='center')

# Biểu đồ 3: Xác suất bão/lũ trung bình theo tuần
ax3 = axes[1, 0]
x = np.arange(len(weeks))
width = 0.35
ax3.bar(x - width/2, summary_detailed['XS bão TB (%)'], width, label='Xác suất bão', color='orange')
ax3.bar(x + width/2, summary_detailed['XS lũ TB (%)'], width, label='Xác suất lũ', color='red')
ax3.set_xlabel('Tuần')
ax3.set_ylabel('Xác suất (%)')
ax3.set_title('Xác suất bão/lũ trung bình theo tuần')
ax3.set_xticks(x)
ax3.set_xticklabels(weeks)
ax3.legend()

# Biểu đồ 4: Số ngày rủi ro cao theo tuần
ax4 = axes[1, 1]
colors = ['green' if x == 0 else 'orange' if x <= 2 else 'red' for x in summary_detailed['Số ngày rủi ro cao']]
ax4.bar(weeks, summary_detailed['Số ngày rủi ro cao'], color=colors)
ax4.set_xlabel('Tuần')
ax4.set_ylabel('Số ngày')
ax4.set_title('Số ngày có rủi ro cao theo tuần')
for i, v in enumerate(summary_detailed['Số ngày rủi ro cao']):
    ax4.text(weeks[i], v + 0.1, str(v), ha='center')

plt.tight_layout()
plt.show()

# HIỂN THỊ LẠI BẢNG TỔNG HỢP VỚI ĐẦY ĐỦ THÔNG TIN
print("\n" + "="*60)
print("BẢNG TỔNG HỢP ĐẦY ĐỦ (KHÔNG BỊ CẮT)")
print("="*60)

# Reset các tham số hiển thị
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', None)
pd.set_option('display.expand_frame_repr', False)

print("\n📊 Bảng tổng hợp theo tuần:")
print(summary_detailed)

# Trả về cấu hình mặc định
pd.reset_option('display.max_rows')
pd.reset_option('display.max_columns')
pd.reset_option('display.width')
pd.reset_option('display.max_colwidth')
pd.reset_option('display.expand_frame_repr')

# VẼ BIỂU ĐỒ DỰ BÁO
fig, axes = plt.subplots(3, 1, figsize=(14, 12))

# Biểu đồ 1: Lượng mưa và xác suất lũ
ax1 = axes[0]
x = range(len(results_df))
ax1.bar(x, results_df['precipitation_sum (mm)'], color='skyblue', alpha=0.7, label='Lượng mưa (mm)')
ax1.set_xlabel('Ngày')
ax1.set_ylabel('Lượng mưa (mm)', color='blue')
ax1.tick_params(axis='y', labelcolor='blue')

ax1_twin = ax1.twinx()
ax1_twin.plot(x, results_df['Xác suất lũ (%)'], color='red', marker='o', label='Xác suất lũ')
ax1_twin.set_ylabel('Xác suất lũ (%)', color='red')
ax1_twin.tick_params(axis='y', labelcolor='red')

ax1.set_title('Dự báo lượng mưa và xác suất lũ 30 ngày')
ax1.set_xticks(x[::3])
ax1.set_xticklabels(results_df['Ngày'][::3], rotation=45)
ax1.legend(loc='upper left')
ax1_twin.legend(loc='upper right')

# Biểu đồ 2: Tốc độ gió và xác suất bão
ax2 = axes[1]
ax2.bar(x, results_df['wind_gusts_10m_max (km/h)'], color='lightgreen', alpha=0.7, label='Gió giật (km/h)')
ax2.set_xlabel('Ngày')
ax2.set_ylabel('Tốc độ gió (km/h)', color='green')
ax2.tick_params(axis='y', labelcolor='green')

ax2_twin = ax2.twinx()
ax2_twin.plot(x, results_df['Xác suất bão (%)'], color='orange', marker='s', label='Xác suất bão')
ax2_twin.set_ylabel('Xác suất bão (%)', color='orange')
ax2_twin.tick_params(axis='y', labelcolor='orange')

ax2.set_title('Dự báo tốc độ gió và xác suất bão 30 ngày')
ax2.set_xticks(x[::3])
ax2.set_xticklabels(results_df['Ngày'][::3], rotation=45)
ax2.legend(loc='upper left')
ax2_twin.legend(loc='upper right')

# Biểu đồ 3: Áp suất và mức độ rủi ro
ax3 = axes[2]
ax3.plot(x, results_df['surface_pressure_mean (hPa)'], color='purple', marker='d', label='Áp suất (hPa)')
ax3.set_xlabel('Ngày')
ax3.set_ylabel('Áp suất (hPa)', color='purple')
ax3.tick_params(axis='y', labelcolor='purple')
ax3.axhline(y=1013, color='gray', linestyle='--', alpha=0.5, label='Áp suất trung bình')

# Thêm màu nền cho mức độ rủi ro
colors = {'Thấp': 'green', 'Trung bình': 'yellow', 'Cao': 'orange', 'Rất cao': 'red'}
for i, risk in enumerate(results_df['Mức độ rủi ro']):
    ax3.axvspan(i-0.5, i+0.5, alpha=0.2, color=colors.get(risk, 'gray'))

ax3.set_title('Dự báo áp suất và mức độ rủi ro (màu nền)')
ax3.set_xticks(x[::3])
ax3.set_xticklabels(results_df['Ngày'][::3], rotation=45)
ax3.legend(loc='upper right')

plt.tight_layout()
plt.show()