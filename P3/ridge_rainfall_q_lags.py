import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler


TEST_RESULT = True
ALPHAS = [0.1, 1, 10, 100, 500]
Q_LAG_WEIGHTS = (0.0, 0.4, 0.7, 1.0)
TARGET_POWER = 0.65
RAIN_WINDOWS = (3, 7, 14)
RAIN_DECAYS = (0.5, 0.75, 0.9)
RECENCY_DECAY = 0.5

print("Loading data from CSV...")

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
prior_rain = np.lib.stride_tricks.sliding_window_view(precipitation[:-1], first_row)[:, ::-1]
prior_q = np.lib.stride_tricks.sliding_window_view(daily_q[:-1], first_row)[:, ::-1]
rain_history = np.column_stack([prior_rain[:, :days].sum(axis=1) for days in RAIN_WINDOWS])
rain_weights = np.array(RAIN_DECAYS) ** np.arange(first_row)[:, np.newaxis]
rain_decay = prior_rain @ rain_weights

rain = np.column_stack((precipitation[first_row:], prior_rain))
rain_events = np.column_stack((rain[:, :3], rain[:, :2].sum(axis=1),
                               rain[:, :3].sum(axis=1), rain[:, :5].sum(axis=1),
                               prior_rain[:, :3].max(axis=1), prior_rain[:, 3:7].max(axis=1),
                               rain_history, rain_decay))
q_features = np.column_stack((prior_q[:, :3], np.sqrt(prior_q[:, :3]),
                              np.sqrt(prior_q[:, :7].mean(axis=1)), np.sqrt(prior_q.mean(axis=1))))
X = np.column_stack((rain_history, prior_rain[:, :7], rain_decay, np.sqrt(rain_events), q_features))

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
sample_weights = np.exp(-RECENCY_DECAY * (train_years.max() - train_years))

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X[train_rows])
X_test_scaled = scaler.transform(X[test_rows])


RIDGE_R2 = []
RIDGE_R2_TRAIN = []

for weight in Q_LAG_WEIGHTS:
    # Learn the correction to a baseline based on the previous day's observed Q.
    train_offset = weight * q_previous[train_rows]
    test_offset = weight * q_previous[test_rows]
    for alpha in ALPHAS:
        print("Calculating R² for previous-Q weight:", weight, "and alpha:", alpha)
        ridge = Ridge(alpha=alpha)
        ridge.fit(X_train_scaled, y_train_power - train_offset, sample_weight=sample_weights)
        y_test_pred = np.maximum(ridge.predict(X_test_scaled) + test_offset, 0) ** (1 / TARGET_POWER)
        RIDGE_R2.append((weight, alpha, r2_score(y_test, y_test_pred)))
        if TEST_RESULT:
            y_train_pred = np.maximum(ridge.predict(X_train_scaled) + train_offset, 0) ** (1 / TARGET_POWER)
            RIDGE_R2_TRAIN.append((weight, alpha, r2_score(y_train, y_train_pred)))


plots = [("Test R²", RIDGE_R2)]
if TEST_RESULT:
    plots.append(("Train R²", RIDGE_R2_TRAIN))

fig, axes = plt.subplots(1, len(plots), figsize=(5.5 * len(plots), 4),
                         layout="constrained", squeeze=False, sharey=True,
                         num="Ridge + Rainfall and Observed Q Lags")
fig.suptitle("Ridge + Rainfall and Observed Q Lags")

for ax, (ylabel, results) in zip(axes.flat, plots):
    for color_index, weight in enumerate(Q_LAG_WEIGHTS):
        points = [(alpha, r2) for lag_weight, alpha, r2 in results if lag_weight == weight]
        alphas, r2_scores = zip(*points)
        ax.semilogx(alphas, r2_scores, marker="o", color=f"C{color_index}",
                    label=f"Previous-Q weight {weight:g}")
    ax.set(xlabel="Alpha", ylabel=ylabel)
    ax.legend()
    ax.grid(alpha=0.25)

plt.show()
