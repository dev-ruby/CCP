import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


TEST_RESULT = True
TREE_WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
MIN_SAMPLES_LEAF = (2, 3, 5, 10)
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
rain_features = np.column_stack((rain_history, prior_rain[:, :7], rain_decay))

rain = np.column_stack((precipitation[first_row:], prior_rain))
grouped_rain = np.column_stack((rain[:, :3], rain[:, 3:5].sum(axis=1), rain[:, 5:8].sum(axis=1),
                                rain[:, 8:].sum(axis=1), rain_decay))
rain_events = np.column_stack((rain[:, :3], rain[:, :2].sum(axis=1),
                               rain[:, :3].sum(axis=1), rain[:, :5].sum(axis=1),
                               prior_rain[:, :3].max(axis=1), prior_rain[:, 3:7].max(axis=1),
                               rain_history, rain_decay))

rows = rows[first_row:]
X = np.array([[float(row[feature]) for feature in features] for row in rows])
y = np.array([float(row["Q"]) for row in rows])
years = np.array([int(row["Date"][:4]) for row in rows])

train_rows = years < 2009
y_train, y_test = y[train_rows], y[~train_rows]
y_train_sqrt = np.sqrt(y_train)
train_years = years[train_rows]
sample_weights = np.exp(-RECENCY_DECAY * (train_years.max() - train_years))

poly = PolynomialFeatures(degree=2, include_bias=False)
ridge_rain = np.column_stack((rain_features, np.sqrt(grouped_rain)))
X_train_ridge = np.column_stack((poly.fit_transform(X[train_rows]), ridge_rain[train_rows]))
X_test_ridge = np.column_stack((poly.transform(X[~train_rows]), ridge_rain[~train_rows]))

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_ridge)
X_test_scaled = scaler.transform(X_test_ridge)
ridge = Ridge(alpha=500)
ridge.fit(X_train_scaled, y_train_sqrt, sample_weight=sample_weights)
ridge_test_pred = np.maximum(ridge.predict(X_test_scaled), 0) ** 2
if TEST_RESULT:
    ridge_train_pred = np.maximum(ridge.predict(X_train_scaled), 0) ** 2

X_tree = np.column_stack((X, rain_features, np.sqrt(rain_events)))
X_train_tree, X_test_tree = X_tree[train_rows], X_tree[~train_rows]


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
                         num="Ridge + Extra Trees Rainfall Ensemble")
fig.suptitle("Ridge + Extra Trees Rainfall Ensemble")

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
