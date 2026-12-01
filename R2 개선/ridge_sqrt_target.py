import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


TEST_RESULT = True
MAX_ITER = 25000
ALPHAS = [0.1, 1, 10, 100, 1000]
RAIN_WINDOWS = (3, 7, 14)
RAIN_DECAYS = (0.5, 0.75, 0.9)
DEGREES = range(2, 6)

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

rows = rows[first_row:]
X = np.array([[float(row[feature]) for feature in features] for row in rows])
y = np.array([float(row["Q"]) for row in rows])

train_rows = np.array([row["Date"] < "2009-01-01" for row in rows])
X_train, X_test = X[train_rows], X[~train_rows]
y_train, y_test = y[train_rows], y[~train_rows]
rain_train, rain_test = rain_features[train_rows], rain_features[~train_rows]
y_train_sqrt = np.sqrt(y_train)


RIDGE_R2 = []
RIDGE_R2_TRAIN = []

for deg in DEGREES:
    poly = PolynomialFeatures(degree=deg, include_bias=False)
    X_train_poly = poly.fit_transform(X_train)
    X_test_poly = poly.transform(X_test)

    X_train_rain = np.column_stack((X_train_poly, rain_train))
    X_test_rain = np.column_stack((X_test_poly, rain_test))

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_rain)
    X_test_scaled = scaler.transform(X_test_rain)

    for alpha in ALPHAS:
        print("Calculating R² for polynomial degree:", deg, "and alpha:", alpha)
        ridge = Ridge(alpha=alpha, max_iter=MAX_ITER)
        ridge.fit(X_train_scaled, y_train_sqrt)
        y_test_pred = np.maximum(ridge.predict(X_test_scaled), 0) ** 2
        RIDGE_R2.append((deg, alpha, r2_score(y_test, y_test_pred)))
        if TEST_RESULT:
            y_train_pred = np.maximum(ridge.predict(X_train_scaled), 0) ** 2
            RIDGE_R2_TRAIN.append((deg, alpha, r2_score(y_train, y_train_pred)))


plots = [("Test R²", RIDGE_R2)]
if TEST_RESULT:
    plots.append(("Train R²", RIDGE_R2_TRAIN))

fig, axes = plt.subplots(1, len(plots), figsize=(5.5 * len(plots), 4),
                         layout="constrained", squeeze=False, sharey=True,
                         num="Ridge + Square Root Target")
fig.suptitle("Ridge + Square Root of Q")

for ax, (ylabel, results) in zip(axes.flat, plots):
    for color_index, degree in enumerate(DEGREES):
        points = [(alpha, r2) for deg, alpha, r2 in results if deg == degree]
        alphas, r2_scores = zip(*points)
        ax.semilogx(alphas, r2_scores, marker="o", color=f"C{color_index}",
                    label=f"Degree {degree}")
    ax.set(xlabel="Alpha", ylabel=ylabel)
    ax.legend()
    ax.grid(alpha=0.25)

plt.show()
