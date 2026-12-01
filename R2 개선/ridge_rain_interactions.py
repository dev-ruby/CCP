import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


TEST_RESULT = True
MAX_ITER = 25000
ALPHAS = [0.1, 1, 10, 100, 1000]
RAIN_WINDOWS = (3, 7, 14)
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
rain_features = np.sqrt(np.column_stack((precipitation[first_row:], prior_rain[:, :3], rain_history)))

rows = rows[first_row:]
X = np.array([[float(row[feature]) for feature in features] for row in rows])
y = np.array([float(row["Q"]) for row in rows])

train_rows = np.array([row["Date"] < "2009-01-01" for row in rows])
X_train, X_test = X[train_rows], X[~train_rows]
y_train, y_test = y[train_rows], y[~train_rows]

rain_poly = PolynomialFeatures(degree=2, include_bias=False)
rain_train = rain_poly.fit_transform(rain_features[train_rows])
rain_test = rain_poly.transform(rain_features[~train_rows])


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
        ridge.fit(X_train_scaled, y_train)
        RIDGE_R2.append((deg, alpha, ridge.score(X_test_scaled, y_test)))
        if TEST_RESULT:
            RIDGE_R2_TRAIN.append((deg, alpha, ridge.score(X_train_scaled, y_train)))


plots = [("Test R²", RIDGE_R2)]
if TEST_RESULT:
    plots.append(("Train R²", RIDGE_R2_TRAIN))

fig, axes = plt.subplots(1, len(plots), figsize=(5.5 * len(plots), 4),
                         layout="constrained", squeeze=False, sharey=True,
                         num="Ridge + Rainfall Interactions")
fig.suptitle("Ridge + Rainfall Interactions")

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
