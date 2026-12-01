import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score


TEST_RESULT = True
ITERATIONS = [50, 100, 150, 250]
MAX_LEAVES = (7, 15, 31)
RAIN_WINDOWS = (3, 7, 14)
RAIN_DECAYS = (0.5, 0.75, 0.9)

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

rows = rows[first_row:]
weather = np.array([[float(row[feature]) for feature in features] for row in rows])
X = np.column_stack((weather, rain_history, prior_rain[:, :7], rain_decay))
y = np.array([float(row["Q"]) for row in rows])

train_rows = np.array([row["Date"] < "2009-01-01" for row in rows])
X_train, X_test = X[train_rows], X[~train_rows]
y_train, y_test = y[train_rows], y[~train_rows]
y_train_sqrt = np.sqrt(y_train)


BOOST_R2 = []
BOOST_R2_TRAIN = []

for leaves in MAX_LEAVES:
    for iterations in ITERATIONS:
        print("Calculating R² for max leaves:", leaves, "and iterations:", iterations)
        boost = HistGradientBoostingRegressor(
            max_iter=iterations, max_leaf_nodes=leaves, learning_rate=0.05,
            min_samples_leaf=20, l2_regularization=1, early_stopping=False, random_state=0,
        )
        boost.fit(X_train, y_train_sqrt)
        y_test_pred = np.maximum(boost.predict(X_test), 0) ** 2
        BOOST_R2.append((leaves, iterations, r2_score(y_test, y_test_pred)))
        if TEST_RESULT:
            y_train_pred = np.maximum(boost.predict(X_train), 0) ** 2
            BOOST_R2_TRAIN.append((leaves, iterations, r2_score(y_train, y_train_pred)))


plots = [("Test R²", BOOST_R2)]
if TEST_RESULT:
    plots.append(("Train R²", BOOST_R2_TRAIN))

fig, axes = plt.subplots(1, len(plots), figsize=(5.5 * len(plots), 4),
                         layout="constrained", squeeze=False, sharey=True,
                         num="Gradient Boosting + Rainfall History")
fig.suptitle("Gradient Boosting + Rainfall History")

for ax, (ylabel, results) in zip(axes.flat, plots):
    for color_index, leaves in enumerate(MAX_LEAVES):
        points = [(iterations, r2) for limit, iterations, r2 in results if limit == leaves]
        iterations, r2_scores = zip(*points)
        ax.plot(iterations, r2_scores, marker="o", color=f"C{color_index}",
                label=f"Max leaves {leaves}")
    ax.set(xlabel="Boosting Iterations", xticks=ITERATIONS, ylabel=ylabel)
    ax.legend()
    ax.grid(alpha=0.25)

plt.show()
