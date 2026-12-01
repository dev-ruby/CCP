import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
import matplotlib.dates as mdates

import warnings
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)


TEST_RESULT = True
MAX_ITER = 25000
ALPHAS = [0.1, 1, 10, 100, 1000]

print("Loading data from CSV...")

csv_path = Path(__file__).resolve().parents[1] / "P1" / "02_선형보간_적용.csv"
with csv_path.open(encoding="utf-8-sig", newline="") as file:
    rows = list(csv.DictReader(file))

features = ["Temp", "Prep", "WS", "RH", "VP"]

X = np.array([[float(row[feature]) for feature in features] for row in rows])
y = np.array([float(row["Q"]) for row in rows])

X_train, y_train = X, y

test_csv_path = Path(__file__).resolve().parent / "2020.csv"
with test_csv_path.open(encoding="utf-8-sig", newline="") as file:
    test_rows = list(csv.DictReader(file))

X_test = np.array([[float(row[feature]) for feature in features] for row in test_rows])
y_test = np.array([float(row["Q"]) for row in test_rows])





poly = PolynomialFeatures(degree=5, include_bias=False)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train_poly)
X_test_scaled = scaler.transform(X_test_poly)

EN = ElasticNet(alpha=10, max_iter=MAX_ITER)
EN.fit(X_train_scaled, y_train)
predicted = EN.predict(X_test_scaled)

print(y_test)
print(predicted)


dates = pd.date_range(start="2020-01-01", end="2020-12-31", freq="D")

fig, ax = plt.subplots(figsize=(16, 5))

ax.plot(dates, y_test, color="black", linewidth=1.0, label="Observed")
ax.plot(dates, np.asarray(predicted).ravel(),
        color="red", linewidth=1.0, alpha=0.8, label="Predicted")

ax.set_title("2020 Observed vs Predicted", fontsize=14)
ax.set_xlabel("Date", fontsize=12)
ax.set_ylabel("Q (m³/s)", fontsize=12)

ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

ax.grid(True, alpha=0.3)
ax.legend(loc="upper right")

plt.tight_layout()
plt.show()