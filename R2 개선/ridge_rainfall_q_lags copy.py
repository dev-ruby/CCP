import csv
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler


TARGET_POWER = 0.65
RAIN_WINDOWS = (3, 7, 14)
RAIN_DECAYS = (0.5, 0.75, 0.9)
RECENCY_DECAY = 0.5

print("Loading data from CSV...")

# =========================
# 데이터 전처리 (기존 코드 유지)
# =========================

project_path = Path(__file__).resolve().parents[1]
csv_path = project_path / "P1" / "02_선형보간_적용.csv"

with csv_path.open(encoding="utf-8-sig", newline="") as file:
    rows = sorted(csv.DictReader(file), key=lambda row: row["Date"])

observed_q = {}
q_path = project_path / "rawdata" / "5_Q.csv"

with q_path.open(encoding="utf-8-sig", newline="") as file:
    for row in csv.DictReader(file):
        if row["Q"].strip():
            value = float(row["Q"])
            if np.isfinite(value) and value >= 0:
                observed_q[row["Date"]] = value

daily_q = []
last_q = np.nan

for row in rows:
    last_q = observed_q.get(row["Date"].replace("-", ""), last_q)
    daily_q.append(last_q)

precipitation = np.array([float(row["Prep"]) for row in rows])

first_row = max(RAIN_WINDOWS)

prior_rain = np.lib.stride_tricks.sliding_window_view(
    precipitation[:-1], first_row
)[:, ::-1]

prior_q = np.lib.stride_tricks.sliding_window_view(
    daily_q[:-1], first_row
)[:, ::-1]

rain_history = np.column_stack([
    prior_rain[:, :days].sum(axis=1)
    for days in RAIN_WINDOWS
])

rain_weights = np.array(RAIN_DECAYS) ** np.arange(first_row)[:, np.newaxis]
rain_decay = prior_rain @ rain_weights

rain = np.column_stack((precipitation[first_row:], prior_rain))

rain_events = np.column_stack((
    rain[:, :3],
    rain[:, :2].sum(axis=1),
    rain[:, :3].sum(axis=1),
    rain[:, :5].sum(axis=1),
    prior_rain[:, :3].max(axis=1),
    prior_rain[:, 3:7].max(axis=1),
    rain_history,
    rain_decay
))

q_features = np.column_stack((
    prior_q[:, :3],
    np.sqrt(prior_q[:, :3]),
    np.sqrt(prior_q[:, :7].mean(axis=1)),
    np.sqrt(prior_q.mean(axis=1))
))

X = np.column_stack((
    rain_history,
    prior_rain[:, :7],
    rain_decay,
    np.sqrt(rain_events),
    q_features
))

rows = rows[first_row:]

y = np.array([float(row["Q"]) for row in rows])
years = np.array([int(row["Date"][:4]) for row in rows])

has_q_history = np.isfinite(prior_q).all(axis=1)

train_rows = (years < 2009) & has_q_history
test_rows = (years >= 2009) & has_q_history

y_train, y_test = y[train_rows], y[test_rows]

y_train_power = y_train ** TARGET_POWER

q_previous = prior_q[:, 0] ** TARGET_POWER

train_years = years[train_rows]

sample_weights = np.exp(
    -RECENCY_DECAY * (train_years.max() - train_years)
)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X[train_rows])
X_test_scaled = scaler.transform(X[test_rows])


# =========================
# Ridge 학습 및 예측
# =========================

weight = 0.0
alpha = 0.1

ridge = Ridge(alpha=alpha)

train_offset = weight * q_previous[train_rows]
test_offset = weight * q_previous[test_rows]

ridge.fit(
    X_train_scaled,
    y_train_power - train_offset,
    sample_weight=sample_weights
)

predicted = np.maximum(
    ridge.predict(X_test_scaled) + test_offset,
    0
) ** (1 / TARGET_POWER)


# =========================
# 결과
# =========================

actual_list = y_test.tolist()
predicted_list = predicted.tolist()

# 날짜별 실제값과 예측값
test_dates = np.array([row["Date"] for row in rows])[test_rows]



import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# 날짜 변환
dates = pd.to_datetime(test_dates)

# 그래프 생성
fig, ax = plt.subplots(figsize=(16, 5))

# 실제값 (검정색)
ax.plot(
    dates, y_test,
    color="black",
    linewidth=1.0,
    label="Observed"
)

# 예측값 (빨간색)
ax.plot(
    dates, predicted,
    color="red",
    linewidth=1.0,
    alpha=0.8,
    label="Predicted"
)

# 제목 및 축 설정
ax.set_title("Ridge Regression (Alpha=0.1, Weight=0)", fontsize=14)
ax.set_xlabel("Date", fontsize=12)
ax.set_ylabel("Q (m³/s)", fontsize=12)

# X축 날짜 표시 (1년 간격)
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

# 격자 및 범례
ax.grid(True, alpha=0.3)
ax.legend(loc="upper right")

plt.tight_layout()
plt.show()