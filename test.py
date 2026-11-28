"""
AI Weather Prediction
Model Testing and Evaluation

Team:
1. Muskan Akasha - Roll No: 102
2. Sumair Ahmed - Roll No: 119

Evaluation:
1. Next-day regression comparison
2. Next-day classification comparison
3. Recursive 7-day forecasting evaluation
"""

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# --------------------------------------------------
# 1. FILE CONFIGURATION
# --------------------------------------------------

DATA_FILE = "processed_weather.csv"

REGRESSION_MODEL_FILE = "model_reg.pkl"
CLASSIFICATION_MODEL_FILE = "model_clf.pkl"
FEATURES_FILE = "features.pkl"

FORECAST_DAYS = 7


# --------------------------------------------------
# 2. LOAD DATA AND MODELS
# --------------------------------------------------

print("\nLoading dataset and trained models...")

df = pd.read_csv(DATA_FILE)

regression_models = joblib.load(REGRESSION_MODEL_FILE)
classification_models = joblib.load(CLASSIFICATION_MODEL_FILE)
feature_information = joblib.load(FEATURES_FILE)

linear_model = regression_models["main"]
xgb_regressor = regression_models["comparison"]

random_forest = classification_models["main"]
xgb_classifier = classification_models["comparison"]

label_encoder = feature_information["label_encoder"]
feature_columns = feature_information["feature_names"]

print("Dataset loaded:", df.shape)


# --------------------------------------------------
# 3. PREPARE FEATURES AND TARGETS
# --------------------------------------------------

X = df[feature_columns]

y_reg = df["target_next_day_temp"]

y_clf = df["target_next_day_summary"]


# --------------------------------------------------
# 4. RECREATE CHRONOLOGICAL TRAIN/TEST SPLIT
# --------------------------------------------------

split_index = int(len(df) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_reg_test = y_reg.iloc[split_index:]
y_clf_test = y_clf.iloc[split_index:]

print("\nTrain samples:", split_index)
print("Test samples:", len(X_test))


# --------------------------------------------------
# 5. NEXT-DAY REGRESSION EVALUATION
# --------------------------------------------------

print("\n" + "=" * 55)
print("NEXT-DAY REGRESSION EVALUATION")
print("=" * 55)

lr_predictions = linear_model.predict(X_test)

xgb_reg_predictions = xgb_regressor.predict(X_test)

lr_mae = mean_absolute_error(
    y_reg_test,
    lr_predictions
)

lr_rmse = np.sqrt(
    mean_squared_error(y_reg_test, lr_predictions)
)

lr_r2 = r2_score(
    y_reg_test,
    lr_predictions
)


xgb_mae = mean_absolute_error(
    y_reg_test,
    xgb_reg_predictions
)

xgb_rmse = np.sqrt(
    mean_squared_error(y_reg_test, xgb_reg_predictions)
)

xgb_r2 = r2_score(
    y_reg_test,
    xgb_reg_predictions
)


print("\nLinear Regression:")
print("MAE:", round(lr_mae, 4))
print("RMSE:", round(lr_rmse, 4))
print("R2 Score:", round(lr_r2, 4))


print("\nXGBoost Regressor:")
print("MAE:", round(xgb_mae, 4))
print("RMSE:", round(xgb_rmse, 4))
print("R2 Score:", round(xgb_r2, 4))


# --------------------------------------------------
# 6. REGRESSION COMPARISON GRAPH
# --------------------------------------------------

plt.figure(figsize=(9, 6))

plt.scatter(
    y_reg_test,
    lr_predictions,
    alpha=0.5,
    label="Linear Regression"
)

plt.scatter(
    y_reg_test,
    xgb_reg_predictions,
    alpha=0.5,
    label="XGBoost Regressor"
)

minimum = min(
    y_reg_test.min(),
    lr_predictions.min(),
    xgb_reg_predictions.min()
)

maximum = max(
    y_reg_test.max(),
    lr_predictions.max(),
    xgb_reg_predictions.max()
)

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--",
    label="Perfect Prediction"
)

plt.xlabel("Actual Temperature (°C)")
plt.ylabel("Predicted Temperature (°C)")

plt.title("Actual vs Predicted Temperature")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig("figures/figure1.png", dpi=300)

plt.close()

print("\nSaved figure1.png")


# --------------------------------------------------
# 7. NEXT-DAY CLASSIFICATION EVALUATION
# --------------------------------------------------

print("\n" + "=" * 55)
print("NEXT-DAY CLASSIFICATION EVALUATION")
print("=" * 55)

rf_predictions = random_forest.predict(X_test)

# XGBoost predictions are encoded numbers.
# Convert them back into weather category names.

xgb_encoded_predictions = xgb_classifier.predict(
    X_test
).astype(int)

xgb_clf_predictions = label_encoder.inverse_transform(
    xgb_encoded_predictions
)


def classification_metrics(actual, predicted):

    return {

        "Accuracy": accuracy_score(
            actual,
            predicted
        ),

        "Precision": precision_score(
            actual,
            predicted,
            average="weighted",
            zero_division=0
        ),

        "Recall": recall_score(
            actual,
            predicted,
            average="weighted",
            zero_division=0
        ),

        "F1 Score": f1_score(
            actual,
            predicted,
            average="weighted",
            zero_division=0
        )
    }


rf_metrics = classification_metrics(
    y_clf_test,
    rf_predictions
)

xgb_clf_metrics = classification_metrics(
    y_clf_test,
    xgb_clf_predictions
)


print("\nRandom Forest Classifier:")

for metric, value in rf_metrics.items():

    print(metric + ":", round(value, 4))


print("\nXGBoost Classifier:")

for metric, value in xgb_clf_metrics.items():

    print(metric + ":", round(value, 4))


# --------------------------------------------------
# 8. CONFUSION MATRIX
# --------------------------------------------------

print("\nGenerating confusion matrix...")

all_weather_classes = feature_information["weather_classes"]

cm = confusion_matrix(
    y_clf_test,
    rf_predictions,
    labels=all_weather_classes
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=all_weather_classes
)

fig, ax = plt.subplots(figsize=(12, 10))

display.plot(
    ax=ax,
    xticks_rotation=45,
    cmap="Blues",
    colorbar=False
)

plt.title("Random Forest Confusion Matrix")
plt.tight_layout()

plt.savefig("figures/figure2.png", dpi=300)

plt.close()

print("Saved figure2.png")


# --------------------------------------------------
# 9. OPTIMIZED BATCH RECURSIVE FORECASTING
# --------------------------------------------------

def recursive_forecast_batch(
    regression_model,
    classification_model,
    start_indices,
    forecast_days=7
):

    # Initialize historical temperatures for all sequences.

    temperature_history = np.vstack([
        df["Temperature (C)"].iloc[i - 7:i + 1].to_numpy()
        for i in start_indices
    ])

    # Prepare all starting feature rows together.

    current_features = (
        X.iloc[start_indices].copy().reset_index(drop=True)
    )

    # Preserve apparent temperature differences.

    apparent_difference = (
        current_features["Apparent Temperature (C)"]
        - current_features["Temperature (C)"]
    ).to_numpy()

    # Obtain initial prediction dates.

    current_dates = pd.to_datetime(dict(
        year=current_features["year"],
        month=current_features["month"],
        day=current_features["day"]
    ))

    predictions = []

    for day in range(forecast_days):

        # Update temperature features for every sequence.

        current_features["Temperature (C)"] = (
            temperature_history[:, -1]
        )

        current_features["Apparent Temperature (C)"] = (
            temperature_history[:, -1] + apparent_difference
        )

        current_features["temp_lag1"] = (
            temperature_history[:, -2]
        )

        current_features["temp_lag2"] = (
            temperature_history[:, -3]
        )

        current_features["temp_lag7"] = (
            temperature_history[:, -8]
        )

        current_features["temp_rolling_mean_3"] = (
            np.mean(temperature_history[:, -3:], axis=1)
        )

        current_features["temp_rolling_mean_7"] = (
            np.mean(temperature_history[:, -7:], axis=1)
        )

        # Update calendar features.

        current_features["year"] = current_dates.dt.year
        current_features["month"] = current_dates.dt.month
        current_features["day"] = current_dates.dt.day
        current_features["day_of_week"] = current_dates.dt.dayofweek

        # Predict all sequences together instead of one at a time.

        input_df = current_features[feature_columns]

        predicted_temperatures = (
            regression_model.predict(input_df)
        )

        predicted_weather = (
            classification_model.predict(input_df)
        )

        # Decode XGBoost weather predictions.

        if classification_model is xgb_classifier:

            predicted_weather = label_encoder.inverse_transform(
                predicted_weather.astype(int)
            )

        predictions.append({
            "temperature": predicted_temperatures.copy(),
            "weather": predicted_weather.copy()
        })

        # Feed predicted temperatures into the next forecast day.

        temperature_history = np.column_stack((
            temperature_history[:, 1:],
            predicted_temperatures
        ))

        # Advance all prediction dates.

        current_dates = current_dates + pd.Timedelta(days=1)

    return predictions


# --------------------------------------------------
# 10. SEVEN-DAY FORECAST EVALUATION
# --------------------------------------------------

print("\n" + "=" * 55)
print("RECURSIVE 7-DAY FORECAST EVALUATION")
print("=" * 55)

forecast_start_indices = np.arange(
    split_index,
    len(df) - FORECAST_DAYS + 1
)

print(
    "\nNumber of 7-day forecast sequences:",
    len(forecast_start_indices)
)

print("\nEvaluating main models...")

# Linear Regression + Random Forest

main_predictions = recursive_forecast_batch(
    linear_model,
    random_forest,
    forecast_start_indices,
    FORECAST_DAYS
)

print("Main models completed!")

print("\nEvaluating comparison models...")

# XGBoost Regressor + XGBoost Classifier

comparison_predictions = recursive_forecast_batch(
    xgb_regressor,
    xgb_classifier,
    forecast_start_indices,
    FORECAST_DAYS
)

print("Comparison models completed!")


# --------------------------------------------------
# 11. COLLECT SEVEN-DAY RESULTS
# --------------------------------------------------

seven_day_results = []

for day in range(FORECAST_DAYS):

    actual_indices = forecast_start_indices + day

    for i, actual_index in enumerate(actual_indices):

        seven_day_results.append({

            "Horizon": day + 1,

            "Actual Temperature": y_reg.iloc[actual_index],

            "LR Temperature": (
                main_predictions[day]["temperature"][i]
            ),

            "XGB Temperature": (
                comparison_predictions[day]["temperature"][i]
            ),

            "Actual Weather": y_clf.iloc[actual_index],

            "RF Weather": (
                main_predictions[day]["weather"][i]
            ),

            "XGB Weather": (
                comparison_predictions[day]["weather"][i]
            )

        })


forecast_df = pd.DataFrame(seven_day_results)


# --------------------------------------------------
# 12. CALCULATE METRICS FOR EACH FORECAST DAY
# --------------------------------------------------

horizon_metrics = []

for day in range(1, FORECAST_DAYS + 1):

    day_data = forecast_df[
        forecast_df["Horizon"] == day
    ]

    horizon_metrics.append({

        "Forecast Day": day,

        "LR MAE": mean_absolute_error(
            day_data["Actual Temperature"],
            day_data["LR Temperature"]
        ),

        "XGB MAE": mean_absolute_error(
            day_data["Actual Temperature"],
            day_data["XGB Temperature"]
        ),

        "RF Accuracy": accuracy_score(
            day_data["Actual Weather"],
            day_data["RF Weather"]
        ),

        "XGB Accuracy": accuracy_score(
            day_data["Actual Weather"],
            day_data["XGB Weather"]
        )

    })


horizon_results = pd.DataFrame(horizon_metrics)

print("\nSeven-Day Forecast Performance:\n")

print(
    horizon_results.round(4).to_string(index=False)
)


# --------------------------------------------------
# 13. SEVEN-DAY TEMPERATURE ERROR GRAPH
# --------------------------------------------------

plt.figure(figsize=(9, 6))

plt.plot(
    horizon_results["Forecast Day"],
    horizon_results["LR MAE"],
    marker="o",
    label="Linear Regression"
)

plt.plot(
    horizon_results["Forecast Day"],
    horizon_results["XGB MAE"],
    marker="s",
    label="XGBoost Regressor"
)

plt.xlabel("Forecast Horizon (Days)")
plt.ylabel("Mean Absolute Error (°C)")

plt.title("Seven-Day Temperature Forecast Error")

plt.xticks(range(1, FORECAST_DAYS + 1))

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig("figures/figure3.png", dpi=300)
plt.close()

print("\nSaved figure3.png")


# --------------------------------------------------
# 14. FINAL TESTING SUMMARY
# --------------------------------------------------

print("\n" + "=" * 55)
print("TESTING AND EVALUATION COMPLETED")
print("=" * 55)

print("\nNext-Day Regression:")
print("Linear Regression MAE:", round(lr_mae, 4))
print("XGBoost Regressor MAE:", round(xgb_mae, 4))

print("\nNext-Day Classification:")

print(
    "Random Forest Accuracy:",
    round(rf_metrics["Accuracy"], 4)
)

print(
    "XGBoost Classifier Accuracy:",
    round(xgb_clf_metrics["Accuracy"], 4)
)

print("\nSeven-Day Evaluation:")
print("Forecast horizons evaluated:", FORECAST_DAYS)
print("Forecast sequences:", len(forecast_start_indices))

print("\nGenerated Graphs:")
print("- figure1.png: Regression comparison")
print("- figure2.png: Random Forest confusion matrix")
print("- figure3.png: Seven-day temperature forecast error")

print("\nAll testing completed successfully!")

