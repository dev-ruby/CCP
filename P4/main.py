import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

import warnings
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)


TEST_RESULT = True
MAX_ITER = 25000
ALPHAS = [0.1, 1, 10, 100, 1000]
# ALPHAS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]
# ALPHAS = [0.1, 0.5, 1, 5, 10]
# ALPHAS = [1,5,10]

print("Loading data from CSV...")

csv_path = Path(__file__).resolve().parents[1] / "P1" / "02_선형보간_적용.csv"
with csv_path.open(encoding="utf-8-sig", newline="") as file:
    rows = list(csv.DictReader(file))

features = ["Temp", "Prep", "WS", "RH", "VP"]
# features = ["Temp", "Prep", "WS", "RH"]
# features = ["Prep", "WS", "RH", "VP"]

X = np.array([[float(row[feature]) for feature in features] for row in rows])
y = np.array([float(row["Q"]) for row in rows])

X_train, y_train = X, y

test_csv_path = Path(__file__).resolve().parent / "2020.csv"
with test_csv_path.open(encoding="utf-8-sig", newline="") as file:
    test_rows = list(csv.DictReader(file))

X_test = np.array([[float(row[feature]) for feature in features] for row in test_rows])
y_test = np.array([float(row["Q"]) for row in test_rows])

LR_R2 = []
RIDGE_R2 = []
LASSO_R2 = []
EN_R2 = []

LR_R2_TRAIN = []
RIDGE_R2_TRAIN = []
LASSO_R2_TRAIN = []
EN_R2_TRAIN = []

for deg in range(2, 6):
    print("Calculating R² for polynomial degree:", deg)
    poly = PolynomialFeatures(degree=deg, include_bias=False)
    X_train_poly = poly.fit_transform(X_train)
    X_test_poly = poly.transform(X_test)

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train_poly)
    X_test_scaled = scaler.transform(X_test_poly)

    lr = LinearRegression()
    lr.fit(X_train_scaled, y_train)

    LR_R2.append((deg, lr.score(X_test_scaled, y_test)))
    if TEST_RESULT:
        LR_R2_TRAIN.append((deg, lr.score(X_train_scaled, y_train)))

    for alpha in ALPHAS:
        print("Calculating R² for polynomial degree:", deg, "and alpha:", alpha)
        ridge = Ridge(alpha=alpha, max_iter=MAX_ITER)
        ridge.fit(X_train_scaled, y_train)
        RIDGE_R2.append((deg, alpha, ridge.score(X_test_scaled, y_test)))
        if TEST_RESULT:
            RIDGE_R2_TRAIN.append((deg, alpha, ridge.score(X_train_scaled, y_train)))

        lasso = Lasso(alpha=alpha, max_iter=MAX_ITER)
        lasso.fit(X_train_scaled, y_train)
        LASSO_R2.append((deg, alpha, lasso.score(X_test_scaled, y_test)))
        if TEST_RESULT:
            LASSO_R2_TRAIN.append((deg, alpha, lasso.score(X_train_scaled, y_train)))

        en = ElasticNet(alpha=alpha, max_iter=MAX_ITER)
        en.fit(X_train_scaled, y_train)
        EN_R2.append((deg, alpha, en.score(X_test_scaled, y_test)))
        if TEST_RESULT:
            EN_R2_TRAIN.append((deg, alpha, en.score(X_train_scaled, y_train)))

_, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
lr_ax, ridge_ax, lasso_ax, en_ax = axes.flat
lasso_ax.sharey(ridge_ax)
en_ax.sharey(ridge_ax)

degrees, lr_scores = zip(*LR_R2)
lr_ax.plot(degrees, lr_scores, marker="o")
lr_ax.set(title="Polynomial LR", xlabel="Degree", xticks=degrees)

for ax, title, results in (
    (ridge_ax, "Ridge", RIDGE_R2),
    (lasso_ax, "Lasso", LASSO_R2),
    (en_ax, "Elastic Net", EN_R2),
):
    for color_index, degree in enumerate(degrees):
        points = [(alpha, r2) for deg, alpha, r2 in results if deg == degree]
        alphas, r2_scores = zip(*points)
        ax.semilogx(alphas, r2_scores, marker="o", color=f"C{color_index}",
                    label=f"Degree {degree}")
    ax.set(title=title, xlabel="Alpha")
    ax.legend()

for ax in axes.flat:
    ax.set_ylabel("Test R²")
    ax.grid(alpha=0.25)

plt.show()


if TEST_RESULT:
    _, axes_train = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    lr_ax_train, ridge_ax_train, lasso_ax_train, en_ax_train = axes_train.flat
    lasso_ax_train.sharey(ridge_ax_train)
    en_ax_train.sharey(ridge_ax_train)

    degrees_train, lr_scores_train = zip(*LR_R2_TRAIN)
    lr_ax_train.plot(degrees_train, lr_scores_train, marker="o")
    lr_ax_train.set(title="Polynomial LR", xlabel="Degree", xticks=degrees_train)

    for ax, title, results in (
        (ridge_ax_train, "Ridge", RIDGE_R2_TRAIN),
        (lasso_ax_train, "Lasso", LASSO_R2_TRAIN),
        (en_ax_train, "Elastic Net", EN_R2_TRAIN),
    ):
        for color_index, degree in enumerate(degrees_train):
            points = [(alpha, r2) for deg, alpha, r2 in results if deg == degree]
            alphas, r2_scores = zip(*points)
            ax.semilogx(alphas, r2_scores, marker="o", color=f"C{color_index}",
                        label=f"Degree {degree}")
        ax.set(title=title, xlabel="Alpha")
        ax.legend()

    for ax in axes_train.flat:
        ax.set_ylabel("Train R²")
        ax.grid(alpha=0.25)

    plt.show()
