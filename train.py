"""
AI Weather Prediction
Model Training Pipeline

Team:
1. Muskan Akasha - Roll No: 102
2. Sumair Ahmed - Roll No: 119

Models:
1. Linear Regression - Temperature Prediction
2. XGBoost Regressor - Temperature Comparison
3. Random Forest - Weather Classification
4. XGBoost Classifier - Weather Classification

Train/Test Split: 80/20 (Chronological)
"""

import pandas as pd
import numpy as np
import joblib

from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBRegressor, XGBClassifier


# --------------------------------------------------
# 1. FILE CONFIGURATION
# --------------------------------------------------

DATA_FILE = "processed_weather.csv"

REGRESSION_MODEL_FILE = "model_reg.pkl"
CLASSIFICATION_MODEL_FILE = "model_clf.pkl"
FEATURES_FILE = "features.pkl"


# --------------------------------------------------
# 2. LOAD PROCESSED DATA
# --------------------------------------------------

print("\nLoading processed weather dataset...")

df = pd.read_csv(DATA_FILE)

print("Dataset shape:", df.shape)


# --------------------------------------------------
# 3. SELECT FEATURES AND TARGETS
# --------------------------------------------------

feature_columns = [
    "Temperature (C)",
    "Apparent Temperature (C)",
    "Humidity",
    "Wind Speed (km/h)",
    "Wind Bearing (degrees)",
    "Visibility (km)",
    "Loud Cover",
    "Pressure (millibars)",
    "year",
    "month",
    "day",
    "day_of_week",
    "temp_lag1",
    "temp_lag2",
    "temp_lag7",
    "temp_rolling_mean_3",
    "temp_rolling_mean_7"
]

regression_target = "target_next_day_temp"
classification_target = "target_next_day_summary"

X = df[feature_columns]

y_reg = df[regression_target]
y_clf = df[classification_target]


# --------------------------------------------------
# 4. CHRONOLOGICAL TRAIN/TEST SPLIT
# --------------------------------------------------

print("\nSplitting dataset chronologically...")

split_index = int(len(df) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_reg_train = y_reg.iloc[:split_index]
y_reg_test = y_reg.iloc[split_index:]

y_clf_train = y_clf.iloc[:split_index]
y_clf_test = y_clf.iloc[split_index:]

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

print("Training percentage: 80%")
print("Testing percentage: 20%")


# --------------------------------------------------
# 5. TRAIN LINEAR REGRESSION
# --------------------------------------------------

print("\nTraining Linear Regression...")

linear_model = LinearRegression()

linear_model.fit(
    X_train,
    y_reg_train
)

print("Linear Regression training completed!")


# --------------------------------------------------
# 6. TRAIN XGBOOST REGRESSOR
# --------------------------------------------------

print("\nTraining XGBoost Regressor...")

xgb_regressor = XGBRegressor(
    n_estimators=200,
    max_depth=3,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="reg:squarederror",
    random_state=42,
    n_jobs=-1
)

xgb_regressor.fit(
    X_train,
    y_reg_train
)

print("XGBoost Regressor training completed!")


# --------------------------------------------------
# 7. ENCODE CLASSIFICATION TARGET
# --------------------------------------------------

print("\nEncoding weather categories...")

label_encoder = LabelEncoder()

# IMPORTANT:
# Fit the encoder only on training labels.
# This prevents information leakage from test data.

y_clf_train_encoded = label_encoder.fit_transform(
    y_clf_train
)

print("Number of training weather classes:",
      len(label_encoder.classes_))

print("Weather classes:")

for weather_class in label_encoder.classes_:
    print("-", weather_class)


# --------------------------------------------------
# 8. TRAIN RANDOM FOREST CLASSIFIER
# --------------------------------------------------

print("\nTraining Random Forest Classifier...")

random_forest = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

random_forest.fit(
    X_train,
    y_clf_train
)

print("Random Forest training completed!")


# --------------------------------------------------
# 9. TRAIN XGBOOST CLASSIFIER
# --------------------------------------------------

print("\nTraining XGBoost Classifier...")

xgb_classifier = XGBClassifier(
    n_estimators=200,
    max_depth=3,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="multi:softprob",
    num_class=len(label_encoder.classes_),
    eval_metric="mlogloss",
    random_state=42,
    n_jobs=-1
)

xgb_classifier.fit(
    X_train,
    y_clf_train_encoded
)

print("XGBoost Classifier training completed!")


# --------------------------------------------------
# 10. SAVE TRAINED MODELS
# --------------------------------------------------

print("\nSaving trained models...")

# Save regression models

regression_models = {
    "main": linear_model,
    "comparison": xgb_regressor
}

joblib.dump(
    regression_models,
    REGRESSION_MODEL_FILE
)


# Save classification models

classification_models = {
    "main": random_forest,
    "comparison": xgb_classifier
}

joblib.dump(
    classification_models,
    CLASSIFICATION_MODEL_FILE
)


# Save feature information and label encoder

all_weather_classes = sorted(
    y_clf.unique().tolist()
)

feature_information = {

    "feature_names": feature_columns,

    "label_encoder": label_encoder,

    "weather_classes": all_weather_classes,

    "encoded_weather_classes": label_encoder.classes_.tolist(),

    "regression_target": regression_target,

    "classification_target": classification_target,

    "split_index": split_index,

    "train_size": len(X_train),

    "test_size": len(X_test)

}

joblib.dump(
    feature_information,
    FEATURES_FILE
)


# --------------------------------------------------
# 11. TRAINING SUMMARY
# --------------------------------------------------

print("\n" + "=" * 50)
print("MODEL TRAINING COMPLETED SUCCESSFULLY")
print("=" * 50)

print("\nRegression Models:")
print("1. Linear Regression (Main)")
print("2. XGBoost Regressor (Comparison)")

print("\nClassification Models:")
print("1. Random Forest (Main)")
print("2. XGBoost Classifier (Comparison)")

print("\nTrain/Test Split: 80/20")

print("\nSaved Files:")
print("-", REGRESSION_MODEL_FILE)
print("-", CLASSIFICATION_MODEL_FILE)
print("-", FEATURES_FILE)

print("\nAll four models have been trained and saved!")

