
"""
AI Weather Prediction
Data Preprocessing Pipeline

Team:
1. Muskan Akasha - Roll No: 102
2. Sumair Ahmed - Roll No: 119

Input: weatherHistory.csv
Output: processed_weather.csv
"""

import pandas as pd
import numpy as np
from pathlib import Path


# --------------------------------------------------
# 1. FILE CONFIGURATION
# --------------------------------------------------

DATA_FILE = Path("weatherHistory.csv")
OUTPUT_FILE = Path("processed_weather.csv")


REQUIRED_COLUMNS = [
    "Formatted Date",
    "Summary",
    "Precip Type",
    "Temperature (C)",
    "Apparent Temperature (C)",
    "Humidity",
    "Wind Speed (km/h)",
    "Wind Bearing (degrees)",
    "Visibility (km)",
    "Loud Cover",
    "Pressure (millibars)",
    "Daily Summary"
]


NUMERIC_COLUMNS = [
    "Temperature (C)",
    "Apparent Temperature (C)",
    "Humidity",
    "Wind Speed (km/h)",
    "Wind Bearing (degrees)",
    "Visibility (km)",
    "Loud Cover",
    "Pressure (millibars)"
]


CATEGORICAL_COLUMNS = [
    "Summary",
    "Precip Type",
    "Daily Summary"
]


# --------------------------------------------------
# 2. CIRCULAR MEAN FOR WIND DIRECTION
# --------------------------------------------------

def circular_mean(series):

    angles = np.deg2rad(series.dropna())

    if len(angles) == 0:
        return np.nan

    sin_mean = np.mean(np.sin(angles))
    cos_mean = np.mean(np.cos(angles))

    if np.isclose(sin_mean, 0) and np.isclose(cos_mean, 0):
        return np.nan

    result = np.rad2deg(
        np.arctan2(sin_mean, cos_mean)
    )

    return result % 360


# --------------------------------------------------
# 3. MISSING VALUE HANDLING
# --------------------------------------------------

def clean_data(data):

    data = data.copy()

    # Convert numerical columns to numeric format
    for col in NUMERIC_COLUMNS:

        data[col] = pd.to_numeric(
            data[col],
            errors="coerce"
        )

    # Replace infinite values with missing values
    data.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

    # Fill numerical missing values using median
    for col in NUMERIC_COLUMNS:

        if data[col].isnull().any():

            median_value = data[col].median()

            if pd.isna(median_value):

                raise ValueError(
                    f"Column {col} contains no valid values."
                )

            data[col] = data[col].fillna(median_value)

    # Fill categorical missing values using mode
    for col in CATEGORICAL_COLUMNS:

        modes = data[col].mode(dropna=True)

        replacement = (
            modes.iloc[0]
            if not modes.empty
            else "Unknown"
        )

        data[col] = data[col].fillna(replacement)

    return data


# --------------------------------------------------
# 4. DAILY AGGREGATION
# --------------------------------------------------

def create_daily_data(data):

    data = data.copy()

    # Extract original calendar date
    data["Date"] = pd.to_datetime(
        data["Formatted Date"].astype(str).str[:10],
        format="%Y-%m-%d",
        errors="coerce"
    )

    # Remove invalid dates
    data.dropna(
        subset=["Date"],
        inplace=True
    )

    # Sort chronologically
    data.sort_values(
        "Date",
        inplace=True
    )

    # Remove exact duplicate observations
    data.drop_duplicates(
        subset=["Formatted Date"],
        keep="first",
        inplace=True
    )

    # Clean missing values
    data = clean_data(data)

    # Aggregate numerical weather measurements
    aggregation = {
        col: "mean"
        for col in NUMERIC_COLUMNS
        if col != "Wind Bearing (degrees)"
    }

    # Use circular mean for wind direction
    aggregation["Wind Bearing (degrees)"] = circular_mean

    # Aggregate categorical columns using mode
    for col in CATEGORICAL_COLUMNS:

        aggregation[col] = (
            lambda x: (
                x.mode().iloc[0]
                if not x.mode().empty
                else "Unknown"
            )
        )

    daily = (
        data.groupby("Date")
        .agg(aggregation)
        .sort_index()
    )

    # Create continuous calendar dates
    full_dates = pd.date_range(
        start=daily.index.min(),
        end=daily.index.max(),
        freq="D"
    )

    daily = daily.reindex(full_dates)
    daily.index.name = "Date"

    # Fill missing daily values using past observations only
    for col in NUMERIC_COLUMNS:

        daily[col] = daily[col].ffill()

    for col in CATEGORICAL_COLUMNS:

        daily[col] = daily[col].ffill()

    # Remove dates without available numerical measurements
    daily.dropna(
        subset=NUMERIC_COLUMNS,
        inplace=True
    )

    return daily


# --------------------------------------------------
# 5. FEATURE ENGINEERING
# --------------------------------------------------

def create_features(daily):

    daily = daily.copy()

    # Calendar features for the next prediction day
    prediction_dates = (
        daily.index + pd.Timedelta(days=1)
    )

    daily["year"] = prediction_dates.year
    daily["month"] = prediction_dates.month
    daily["day"] = prediction_dates.day
    daily["day_of_week"] = prediction_dates.dayofweek

    # Temperature lag features
    daily["temp_lag1"] = (
        daily["Temperature (C)"].shift(1)
    )

    daily["temp_lag2"] = (
        daily["Temperature (C)"].shift(2)
    )

    daily["temp_lag7"] = (
        daily["Temperature (C)"].shift(7)
    )

    # Rolling averages
    daily["temp_rolling_mean_3"] = (
        daily["Temperature (C)"]
        .rolling(window=3, min_periods=3)
        .mean()
    )

    daily["temp_rolling_mean_7"] = (
        daily["Temperature (C)"]
        .rolling(window=7, min_periods=7)
        .mean()
    )

    # Regression target: next day's temperature
    daily["target_next_day_temp"] = (
        daily["Temperature (C)"].shift(-1)
    )

    # Classification target: next day's weather type
    daily["target_next_day_summary"] = (
        daily["Summary"].shift(-1)
    )

    return daily


# --------------------------------------------------
# 6. SELECT MODEL FEATURES AND TARGETS
# --------------------------------------------------

def prepare_dataset(daily):

    feature_columns = NUMERIC_COLUMNS + [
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

    target_columns = [
        "target_next_day_temp",
        "target_next_day_summary"
    ]

    processed = daily[
        feature_columns + target_columns
    ].copy()

    # Replace infinite values
    processed.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

    # Remove rows without complete features or targets
    processed.dropna(inplace=True)

    # Ensure chronological ordering
    processed = processed.reset_index(drop=True)

    return processed, feature_columns


# --------------------------------------------------
# 7. DATA VALIDATION
# --------------------------------------------------

def validate_dataset(processed, feature_columns):

    if processed.empty:

        raise ValueError(
            "Processed dataset is empty."
        )

    if processed.isnull().sum().sum() > 0:

        raise ValueError(
            "Missing values detected in processed data."
        )

    # Validate numerical columns separately
    numeric_validation_columns = (
        feature_columns + ["target_next_day_temp"]
    )

    numeric_data = processed[
        numeric_validation_columns
    ].to_numpy(dtype=float)

    if not np.isfinite(numeric_data).all():

        raise ValueError(
            "Infinite or invalid numerical values detected."
        )

    if not processed.columns.is_unique:

        raise ValueError(
            "Duplicate column names detected."
        )

    if len(feature_columns) != 17:

        raise ValueError(
            "Unexpected number of model features."
        )

    if processed["target_next_day_summary"].nunique() < 2:

        raise ValueError(
            "Classification target contains fewer than two classes."
        )

    print("\nDATA VALIDATION PASSED!")


# --------------------------------------------------
# 8. MAIN EXECUTION
# --------------------------------------------------

def main():

    print("Loading weatherHistory.csv...")

    if not DATA_FILE.exists():

        raise FileNotFoundError(
            "weatherHistory.csv not found. "
            "Place it in the project directory."
        )

    data = pd.read_csv(DATA_FILE)

    print("Original dataset shape:", data.shape)

    # Check required columns
    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in data.columns
    ]

    if missing:

        raise ValueError(
            f"Missing required columns: {missing}"
        )

    data = data[REQUIRED_COLUMNS].copy()

    print("\nCleaning and aggregating data...")

    daily = create_daily_data(data)

    print("Daily dataset shape:", daily.shape)

    print("\nCreating features and targets...")

    daily = create_features(daily)

    processed, feature_columns = prepare_dataset(daily)

    # Validate processed dataset
    validate_dataset(
        processed,
        feature_columns
    )

    # Save processed dataset
    processed.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # Display final information
    print("\n" + "=" * 50)
    print("PREPROCESSING COMPLETED SUCCESSFULLY")
    print("=" * 50)

    print("Original rows:", len(data))
    print("Daily observations:", len(daily))
    print("Processed rows:", len(processed))
    print("Number of features:", len(feature_columns))

    print("\nFeatures:")

    for feature in feature_columns:

        print("-", feature)

    print("\nTargets:")

    print("- target_next_day_temp (Regression)")
    print("- target_next_day_summary (Classification)")

    print("\nFinal dataset shape:", processed.shape)

    print("\nMissing values:")
    print(processed.isnull().sum().sum())

    print("\nWeather type distribution:")

    print(
        processed["target_next_day_summary"]
        .value_counts()
    )

    print("\nFirst five records:")

    print(processed.head())

    print("\nSaved file:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
