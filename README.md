# AI Weather Prediction

Predicts **next-day temperature**, **next-day weather condition**, and a **recursive 7-day temperature forecast** from historical daily weather data. Includes a Streamlit web app for interactive forecasting.

**Course:** AI (5C), Bahria University, Islamabad — Semester Project
**Instructor:** Ms Afrah Naeem

**Team**

| Name | Roll No. |
|---|---|
| Muskan Akasha | 102 |
| Sumair Ahmed | 119 |

---

## Problem

Given today's weather and the previous week's temperatures, forecast tomorrow's temperature and weather condition, then extend the temperature forecast to 7 days by feeding each prediction back into the model.

## Dataset

- **Source:** "Weather in Szeged 2006–2016" (hourly observations, Szeged, Hungary) — `weatherHistory.csv` (~96k hourly rows).
- **Processed data:** `processed_weather.csv` — 4,010 daily rows (2006-01-09 to 2016-12-31), created by `preprocess.py`. Preprocessing steps:
  1. Parse dates, sort chronologically and drop duplicate timestamps.
  2. Fill missing values (median for numeric columns, mode for categorical).
  3. Aggregate hourly rows to daily values: mean for numeric columns, circular mean for wind bearing, mode for the weather summary.
  4. Reindex to continuous calendar days and forward-fill any gaps (past values only).
  5. Build features: calendar features for the day being predicted, temperature lags (1, 2, 7 days) and rolling means (3 and 7 days).
  6. Build targets: next day's temperature (`target_next_day_temp`) and next day's weather summary (`target_next_day_summary`).
- **Split:** 80/20 **chronological** (3,208 train / 802 test). No shuffling, so the test set is strictly later in time than the training set.

> Note: `Loud Cover` (the dataset's spelling of cloud cover) is 0 for every row, so it carries no information for the models.

## Models

| Task | Main model | Comparison model |
|---|---|---|
| Temperature (regression) | Linear Regression | XGBoost Regressor |
| Weather condition (classification) | Random Forest | XGBoost Classifier |

## Results (test set, 802 days)

**Next-day temperature**

| Model | MAE (°C) | RMSE (°C) | R² |
|---|---|---|---|
| Baseline: tomorrow = today | 1.51 | 2.05 | 0.940 |
| Linear Regression | 1.41 | 1.88 | 0.949 |
| XGBoost Regressor | 1.41 | 1.82 | 0.952 |

**Next-day weather condition**

| Model | Accuracy | Weighted F1 | Macro F1 |
|---|---|---|---|
| Baseline: always "Partly Cloudy" | 0.304 | 0.142 | 0.047 |
| Random Forest | 0.444 | 0.415 | 0.167 |
| XGBoost Classifier | 0.469 | 0.448 | — |

**Recursive 7-day temperature MAE (°C)** — error grows with horizon from about 1.4 (day 1) to about 3.8 (day 7). Full per-day table is printed by `test.py` and plotted in `figures/figure3.png`.

Figures produced by `test.py`: `figures/figure1.png` (actual vs predicted), `figures/figure2.png` (Random Forest confusion matrix), `figures/figure3.png` (7-day error).

## Ablation and error analysis

`analysis.py` retrains the models with one feature group removed at a time (results in `results/ablation.csv`). Note that this retrained "all features" row differs slightly from the saved Random Forest above, so compare each row to the reference row only.

| Setting | LR MAE | XGB MAE | RF Accuracy |
|---|---|---|---|
| All features (reference) | 1.411 | 1.414 | 0.436 |
| Without lag + rolling features | 1.467 | 1.404 | 0.414 |
| Without calendar features | 1.438 | 1.465 | 0.415 |
| Without humidity, wind, visibility, pressure | 1.452 | 1.484 | 0.360 |

Findings:
- Today's temperature already carries most of the signal for temperature forecasting; lag and rolling features add very little (and do not help XGBoost at all).
- The other weather measurements matter most for weather-condition classification (accuracy drops from 0.436 to 0.360 without them).
- Temperature error is largest in January and April (MAE about 1.7–1.8 °C) and smallest in December (1.0 °C). About 10% of test days have an error above 3 °C; the five worst misses (6.6–7.9 °C) are sudden temperature swings that a model using only past temperatures cannot anticipate.
- The classifier mainly confuses neighbouring cloud levels (Mostly Cloudy ↔ Partly Cloudy ↔ Overcast). It never correctly predicts "Clear" (51 test days) or any of the rare classes, which have 1–3 test examples each.

## Project structure

```
.
├── app.py                  # Streamlit web app
├── preprocess.py           # Hourly -> daily data, features and targets
├── train.py                # Trains all four models, saves them
├── test.py                 # Evaluates models, generates figures
├── analysis.py             # Baselines, ablation study, error analysis
├── results/                # CSV outputs and figure4.png from analysis.py
├── processed_weather.csv   # Daily dataset (created by preprocess.py)
├── weatherHistory.csv      # Original hourly dataset
├── model_reg.pkl           # Saved regression models   (created by train.py)
├── model_clf.pkl           # Saved classification models (created by train.py)
├── features.pkl            # Feature names + label encoder (created by train.py)
├── figures/                 # Visualizations
├── requirements.txt
└── README.md
```

## Setup

Requires Python 3.10+ (developed on 3.12).

```bash
git clone <YOUR_REPO_URL>
cd <YOUR_REPO_NAME>

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

## Usage

Run everything from the project folder (files are loaded by relative path).

**1. Preprocess the data** (optional: `processed_weather.csv` is already included; this regenerates it from `weatherHistory.csv`)

```bash
python preprocess.py
```

**2. Train the models** (regenerates the three `.pkl` files)

```bash
python train.py
```

**3. Evaluate** (prints metrics and regenerates the three figures)

```bash
python test.py
```

**4. Baselines, ablation and error analysis** (saves CSVs and `figure4.png` in `results/`)

```bash
python analysis.py
```

**5. Launch the web app**

```bash
streamlit run app.py
```

Enter today's weather and the previous 7 days' temperatures, then press **Predict** to get tomorrow's forecast and a 7-day outlook.

## How the 7-day forecast works

Each day's predicted temperature is appended to the temperature history, and the lag and rolling-mean features are recomputed for the next day. Humidity, wind, visibility and pressure are held at their starting values because future measurements are not available. This is why error increases with forecast horizon.

## Limitations

- Trained on one location (Szeged, Hungary); forecasts for other climates will not be reliable.
- Weather-condition classification is difficult: there are 13 classes, most of them rare, so accuracy is modest (about 44–47%).
- Linear Regression and XGBoost perform almost identically for temperature, and both beat the "tomorrow = today" baseline by only about 0.1 °C MAE. Today's temperature carries most of the predictive signal.
- Non-temperature inputs are not forecast in the 7-day mode.

## Future work

Add a validation set and hyperparameter tuning, try sequence models (e.g. LSTM), and forecast humidity/pressure alongside temperature.
