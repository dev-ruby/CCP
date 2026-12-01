import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler


TEST_RESULT = True
TREE_WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
MIN_SAMPLES_LEAF = (2, 3, 5, 10)
RAIN_WINDOWS = (3, 7, 14)
RAIN_DECAYS = (0.5, 0.75, 0.9)
TARGET_POWER = 0.65
Q_LAG_WEIGHT = 0.7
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
rain_features = np.column_stack((rain_history, prior_rain[:, :7], rain_decay, np.sqrt(rain_events)))
q_features = np.column_stack((np.sqrt(prior_q[:, :3]), np.sqrt(prior_q[:, :7].mean(axis=1)),
                              np.sqrt(prior_q.mean(axis=1))))

rows = rows[first_row:]
features = ["Temp", "Prep", "WS", "RH", "VP"]
weather = np.array([[float(row[feature]) for feature in features] for row in rows])
y = np.array([float(row["Q"]) for row in rows])
years = np.array([int(row["Date"][:4]) for row in rows])

has_q_history = np.isfinite(prior_q).all(axis=1)
train_rows = (years < 2009) & has_q_history
test_rows = (years >= 2009) & has_q_history
y_train, y_test = y[train_rows], y[test_rows]
y_train_sqrt = np.sqrt(y_train)
train_years = years[train_rows]
sample_weights = np.exp(-RECENCY_DECAY * (train_years.max() - train_years))

X_ridge = np.column_stack((rain_features, prior_q[:, :3], q_features))
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_ridge[train_rows])
X_test_scaled = scaler.transform(X_ridge[test_rows])
q_offset = Q_LAG_WEIGHT * prior_q[:, 0] ** TARGET_POWER
ridge = Ridge(alpha=1)
ridge.fit(X_train_scaled, y_train ** TARGET_POWER - q_offset[train_rows],
          sample_weight=sample_weights)
ridge_test_power = ridge.predict(X_test_scaled) + q_offset[test_rows]
ridge_test_pred = np.maximum(ridge_test_power, 0) ** (1 / TARGET_POWER)
if TEST_RESULT:
    ridge_train_power = ridge.predict(X_train_scaled) + q_offset[train_rows]
    ridge_train_pred = np.maximum(ridge_train_power, 0) ** (1 / TARGET_POWER)

X_tree = np.column_stack((weather, rain_features, q_features))
X_train_tree, X_test_tree = X_tree[train_rows], X_tree[test_rows]


ENSEMBLE_R2 = []
ENSEMBLE_R2_TRAIN = []

for leaf_size in MIN_SAMPLES_LEAF:
    print("Calculating R² for minimum leaf size:", leaf_size)
    trees = ExtraTreesRegressor(n_estimators=100, min_samples_leaf=leaf_size, random_state=0)
    trees.fit(X_train_tree, y_train_sqrt)
    tree_test_pred = np.maximum(trees.predict(X_test_tree), 0) ** 2
    if TEST_RESULT:
        tree_train_pred = np.maximum(trees.predict(X_train_tree), 0) ** 2

    for weight in TREE_WEIGHTS:
        y_test_pred = (1 - weight) * ridge_test_pred + weight * tree_test_pred
        ENSEMBLE_R2.append((leaf_size, weight, r2_score(y_test, y_test_pred)))
        if TEST_RESULT:
            y_train_pred = (1 - weight) * ridge_train_pred + weight * tree_train_pred
            ENSEMBLE_R2_TRAIN.append((leaf_size, weight, r2_score(y_train, y_train_pred)))


plots = [("Test R²", ENSEMBLE_R2)]
if TEST_RESULT:
    plots.append(("Train R²", ENSEMBLE_R2_TRAIN))

fig, axes = plt.subplots(1, len(plots), figsize=(5.5 * len(plots), 4),
                         layout="constrained", squeeze=False, sharey=True,
                         num="Ridge + Extra Trees with Observed Q")
fig.suptitle("Ridge + Extra Trees with Observed Q")

for ax, (ylabel, results) in zip(axes.flat, plots):
    for color_index, leaf_size in enumerate(MIN_SAMPLES_LEAF):
        points = [(weight, r2) for size, weight, r2 in results if size == leaf_size]
        weights, r2_scores = zip(*points)
        ax.plot(weights, r2_scores, marker="o", color=f"C{color_index}",
                label=f"Min leaf samples {leaf_size}")
    ax.set(xlabel="Extra Trees Weight", xticks=TREE_WEIGHTS, ylabel=ylabel)
    ax.legend()
    ax.grid(alpha=0.25)

plt.show()
