"""
AI Weather Prediction
Baselines, Ablation Study and Error Analysis

Team:
1. Muskan Akasha - Roll No: 102
2. Sumair Ahmed - Roll No: 119

Run after train.py:
    python analysis.py

Outputs (saved in results/):
    baselines.csv, ablation.csv, per_class_report.csv,
    monthly_mae.csv, worst_days.csv, figure4.png
"""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from xgboost import XGBRegressor


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

DATA_FILE = "processed_weather.csv"
REGRESSION_MODEL_FILE = "model_reg.pkl"
CLASSIFICATION_MODEL_FILE = "model_clf.pkl"
FEATURES_FILE = "features.pkl"
RESULTS_DIR = Path("results")

TARGET_REG = "target_next_day_temp"
TARGET_CLF = "target_next_day_summary"

# Feature groups used for the ablation study
CALENDAR = ["year", "month", "day", "day_of_week"]
LAGS = ["temp_lag1", "temp_lag2", "temp_lag7",
        "temp_rolling_mean_3", "temp_rolling_mean_7"]
OTHER_WEATHER = ["Humidity", "Wind Speed (km/h)", "Wind Bearing (degrees)",
                 "Visibility (km)", "Loud Cover", "Pressure (millibars)"]

RESULTS_DIR.mkdir(exist_ok=True)


# --------------------------------------------------
# 2. LOAD DATA AND SAVED MODELS (same split as train.py)
# --------------------------------------------------

df = pd.read_csv(DATA_FILE)

regression_models = joblib.load(REGRESSION_MODEL_FILE)
classification_models = joblib.load(CLASSIFICATION_MODEL_FILE)
feature_information = joblib.load(FEATURES_FILE)

feature_columns = feature_information["feature_names"]
split_index = int(len(df) * 0.80)

X = df[feature_columns]
X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
y_reg_train, y_reg_test = (df[TARGET_REG].iloc[:split_index],
                           df[TARGET_REG].iloc[split_index:])
y_clf_train, y_clf_test = (df[TARGET_CLF].iloc[:split_index],
                           df[TARGET_CLF].iloc[split_index:])

linear_model = regression_models["main"]
xgb_regressor = regression_models["comparison"]
random_forest = classification_models["main"]

print(f"Train: {len(X_train)} days | Test: {len(X_test)} days")


def regression_scores(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted),
    }


# --------------------------------------------------
# 3. BASELINE COMPARISON
# --------------------------------------------------

print("\n" + "=" * 55)
print("BASELINE COMPARISON")
print("=" * 55)

# Persistence baseline: tomorrow's temperature equals today's.
persistence = X_test["Temperature (C)"].to_numpy()

# Majority-class baseline: always predict the most common training class.
majority_class = y_clf_train.mode()[0]
majority_predictions = np.full(len(y_clf_test), majority_class)

rf_predictions = random_forest.predict(X_test)

baseline_rows = [
    {"Task": "Temperature", "Model": "Persistence baseline (tomorrow = today)",
     **regression_scores(y_reg_test, persistence)},
    {"Task": "Temperature", "Model": "Linear Regression",
     **regression_scores(y_reg_test, linear_model.predict(X_test))},
    {"Task": "Temperature", "Model": "XGBoost Regressor",
     **regression_scores(y_reg_test, xgb_regressor.predict(X_test))},
]

classification_rows = [
    {"Task": "Weather condition",
     "Model": f"Majority-class baseline ('{majority_class}')",
     "Accuracy": accuracy_score(y_clf_test, majority_predictions),
     "Weighted F1": f1_score(y_clf_test, majority_predictions,
                             average="weighted", zero_division=0),
     "Macro F1": f1_score(y_clf_test, majority_predictions,
                          average="macro", zero_division=0)},
    {"Task": "Weather condition", "Model": "Random Forest",
     "Accuracy": accuracy_score(y_clf_test, rf_predictions),
     "Weighted F1": f1_score(y_clf_test, rf_predictions,
                             average="weighted", zero_division=0),
     "Macro F1": f1_score(y_clf_test, rf_predictions,
                          average="macro", zero_division=0)},
]

baselines = pd.concat(
    [pd.DataFrame(baseline_rows), pd.DataFrame(classification_rows)],
    ignore_index=True,
)
print(baselines.round(4).to_string(index=False))
baselines.to_csv(RESULTS_DIR / "baselines.csv", index=False)


# --------------------------------------------------
# 4. ABLATION STUDY (which feature group matters?)
# --------------------------------------------------

print("\n" + "=" * 55)
print("ABLATION STUDY (models retrained on each feature subset)")
print("=" * 55)

ablations = {
    "All features (reference)": [],
    "Without lag + rolling features": LAGS,
    "Without calendar features": CALENDAR,
    "Without 'year' only": ["year"],
    "Without other weather (humidity, wind, ...)": OTHER_WEATHER,
    "Without 'Loud Cover' only (constant column)": ["Loud Cover"],
}

ablation_rows = []

for name, removed in ablations.items():

    kept = [c for c in feature_columns if c not in removed]

    lr = LinearRegression().fit(X_train[kept], y_reg_train)
    xgb = XGBRegressor(
        n_estimators=200, max_depth=3, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        random_state=42, n_jobs=-1,
    ).fit(X_train[kept], y_reg_train)
    rf = RandomForestClassifier(
        n_estimators=200, class_weight="balanced",
        random_state=42, n_jobs=-1,
    ).fit(X_train[kept], y_clf_train)

    ablation_rows.append({
        "Setting": name,
        "Features": len(kept),
        "LR MAE": mean_absolute_error(y_reg_test, lr.predict(X_test[kept])),
        "XGB MAE": mean_absolute_error(y_reg_test, xgb.predict(X_test[kept])),
        "RF Accuracy": accuracy_score(y_clf_test, rf.predict(X_test[kept])),
        "RF Macro F1": f1_score(y_clf_test, rf.predict(X_test[kept]),
                                average="macro", zero_division=0),
    })

ablation = pd.DataFrame(ablation_rows)
print(ablation.round(4).to_string(index=False))
ablation.to_csv(RESULTS_DIR / "ablation.csv", index=False)


# --------------------------------------------------
# 5. CLASSIFICATION ERROR ANALYSIS
# --------------------------------------------------

print("\n" + "=" * 55)
print("CLASSIFICATION ERROR ANALYSIS (Random Forest)")
print("=" * 55)

report = pd.DataFrame(
    classification_report(
        y_clf_test, rf_predictions, output_dict=True, zero_division=0
    )
).T

per_class = report.drop(
    index=["accuracy", "macro avg", "weighted avg"]
).sort_values("support", ascending=False)

print(per_class.round(3).to_string())
report.to_csv(RESULTS_DIR / "per_class_report.csv")

# Classes that appear in the test set but are never predicted
never_predicted = per_class[
    (per_class["support"] > 0) & (per_class["recall"] == 0)
].index.tolist()
print("\nClasses in the test set that the model never gets right:")
print(never_predicted if never_predicted else "None")

# Most frequent confusions (actual -> predicted)
classes = sorted(set(y_clf_test) | set(rf_predictions))
cm = pd.DataFrame(
    confusion_matrix(y_clf_test, rf_predictions, labels=classes),
    index=classes, columns=classes,
)
confusions = [
    (actual, predicted, int(cm.loc[actual, predicted]))
    for actual in classes for predicted in classes
    if actual != predicted and cm.loc[actual, predicted] > 0
]
confusions.sort(key=lambda item: item[2], reverse=True)

print("\nTop 5 confusions (actual -> predicted : count):")
for actual, predicted, count in confusions[:5]:
    print(f"  {actual} -> {predicted} : {count}")


# --------------------------------------------------
# 6. REGRESSION ERROR ANALYSIS
# --------------------------------------------------

print("\n" + "=" * 55)
print("REGRESSION ERROR ANALYSIS (Linear Regression)")
print("=" * 55)

lr_predictions = linear_model.predict(X_test)
errors = pd.DataFrame({
    "year": X_test["year"].to_numpy(),
    "month": X_test["month"].to_numpy(),
    "day": X_test["day"].to_numpy(),
    "actual": y_reg_test.to_numpy(),
    "predicted": lr_predictions,
})
errors["abs_error"] = (errors["actual"] - errors["predicted"]).abs()

monthly_mae = (
    errors.groupby("month")["abs_error"].mean().rename("MAE").reset_index()
)
print("\nMAE by month of the predicted day:")
print(monthly_mae.round(3).to_string(index=False))
monthly_mae.to_csv(RESULTS_DIR / "monthly_mae.csv", index=False)

worst = errors.sort_values("abs_error", ascending=False).head(5)
print("\n5 worst predictions:")
print(worst.round(2).to_string(index=False))
worst.to_csv(RESULTS_DIR / "worst_days.csv", index=False)

share_big = (errors["abs_error"] > 3).mean() * 100
print(f"\nShare of test days with error above 3 degrees C: {share_big:.1f}%")


# --------------------------------------------------
# 7. FIGURE (readable in black and white)
# --------------------------------------------------

plt.figure(figsize=(8, 5))
plt.bar(
    monthly_mae["month"], monthly_mae["MAE"],
    color="lightgray", edgecolor="black", hatch="//",
)
plt.axhline(
    errors["abs_error"].mean(), color="black", linestyle="--",
    label=f"Overall MAE = {errors['abs_error'].mean():.2f}",
)
plt.xlabel("Month of predicted day")
plt.ylabel("Mean Absolute Error (°C)")
plt.title("Linear Regression Next-Day Error by Month")
plt.xticks(range(1, 13))
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "figure4.png", dpi=300)
plt.close()

print("\nSaved results to the 'results/' folder.")
