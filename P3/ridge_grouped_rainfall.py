import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


TEST_RESULT = True
ALPHAS = [10, 100, 250, 500, 1000]
TARGET_POWERS = (0.35, 0.5, 0.65, 0.8)
RAIN_WINDOWS = (3, 7, 14)
RAIN_DECAYS = (0.5, 0.75, 0.9)
RECENCY_DECAY = 0.1

print("Loading data from CSV...")

csv_path = Path(__file__).resolve().parents[1] / "P1" / "02_선형보간_적용.csv"
with csv_path.open(encoding="utf-8-sig", newline="") as file:
    rows = sorted(csv.DictReader(file), key=lambda row: row["Date"])

features = ["Temp", "Prep", "WS", "RH", "VP"]
precipitation = np.array([float(row["Prep"]) for row in rows])
first_row = max(RAIN_WINDOWS)
prior_rain = np.lib.stride_tricks.sliding_window_view(precipitation[:-1], first_row)[:, ::-1]
rain_history = np.column_stack([prior_rain[:, :days].sum(axis=1) for days in RAIN_WINDOWS])
rain_weights = np.array(RAIN_DECAYS) ** np.arange(first_row)[:, np.newaxis]
rain_decay = prior_rain @ rain_weights


grouped_rain = np.column_stack((precipitation[first_row:], prior_rain[:, :2],
                                prior_rain[:, 2:4].sum(axis=1),
                                prior_rain[:, 4:7].sum(axis=1),
                                prior_rain[:, 7:].sum(axis=1), rain_decay))
rain_features = np.column_stack((rain_history, prior_rain[:, :7], rain_decay,
                                 np.sqrt(grouped_rain)))

rows = rows[first_row:]
X = np.array([[float(row[feature]) for feature in features] for row in rows])
y = np.array([float(row["Q"]) for row in rows])
years = np.array([int(row["Date"][:4]) for row in rows])

train_rows = years < 2009
y_train, y_test = y[train_rows], y[~train_rows]
train_years = years[train_rows]
sample_weights = np.exp(-RECENCY_DECAY * (train_years.max() - train_years))

poly = PolynomialFeatures(degree=2, include_bias=False)
X_train = np.column_stack((poly.fit_transform(X[train_rows]), rain_features[train_rows]))
X_test = np.column_stack((poly.transform(X[~train_rows]), rain_features[~train_rows]))

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


RIDGE_R2 = []
RIDGE_R2_TRAIN = []

for power in TARGET_POWERS:
    y_train_power = y_train ** power
    for alpha in ALPHAS:
        print("Calculating R² for target power:", power, "and alpha:", alpha)
        ridge = Ridge(alpha=alpha)
        ridge.fit(X_train_scaled, y_train_power, sample_weight=sample_weights)
        y_test_pred = np.maximum(ridge.predict(X_test_scaled), 0) ** (1 / power)
        RIDGE_R2.append((power, alpha, r2_score(y_test, y_test_pred)))
        if TEST_RESULT:
            y_train_pred = np.maximum(ridge.predict(X_train_scaled), 0) ** (1 / power)
            RIDGE_R2_TRAIN.append((power, alpha, r2_score(y_train, y_train_pred)))


plots = [("Test R²", RIDGE_R2)]
if TEST_RESULT:
    plots.append(("Train R²", RIDGE_R2_TRAIN))

fig, axes = plt.subplots(1, len(plots), figsize=(5.5 * len(plots), 4),
                         layout="constrained", squeeze=False, sharey=True,
                         num="Ridge + Grouped Rainfall")
fig.suptitle("Ridge + Grouped Rainfall")

for ax, (ylabel, results) in zip(axes.flat, plots):
    for color_index, power in enumerate(TARGET_POWERS):
        points = [(alpha, r2) for exponent, alpha, r2 in results if exponent == power]
        alphas, r2_scores = zip(*points)
        ax.semilogx(alphas, r2_scores, marker="o", color=f"C{color_index}",
                    label=f"Q power {power}")
    ax.set(xlabel="Alpha", ylabel=ylabel)
    ax.legend()
    ax.grid(alpha=0.25)

plt.show()
