# AI Weather Prediction

A Machine Learning-based weather prediction system that forecasts next-day temperature, next-day weather conditions, and temperature for the next 7 days using historical weather data. The project also includes an interactive Streamlit web application.

## 1. Project Title and Team Members

**Project:** AI Weather Prediction

| Team Member | Roll Number |
|---|---:|
| Muskan Akasha | 102 |
| Sumair Ahmed | 119 |

## 2. Project Description

Weather forecasting helps people understand upcoming weather conditions and plan their daily activities. This project uses historical weather observations and Machine Learning algorithms to predict the next day's average temperature and weather condition.

It also generates a recursive 7-day temperature forecast by using each predicted temperature as an input for the following day's prediction. An interactive Streamlit application allows users to enter weather information and view the forecasts.

## 3. Requirements and Installation

### Software Requirements

- **Python:** 3.10 or later (developed using Python 3.12).
- **Operating System:** Windows, macOS, or Linux.
- **IDE/Environment:** VS Code, PyCharm, or a terminal.

### Required Python Libraries

All required libraries are listed in `requirements.txt`.

| Library | Purpose |
|---|---|
| scikit-learn | Machine Learning models and evaluation |
| NumPy | Numerical calculations |
| Pandas | Data processing and manipulation |
| Joblib | Saving and loading trained models |
| XGBoost | Comparison Machine Learning models |
| Matplotlib | Generating graphs and visualizations |
| Streamlit | Interactive web application |
| Altair | Data visualization support |

### Installation Steps

**Step 1: Clone the GitHub repository**

```bash
git clone https://github.com/oshaka-33/Weather-Prediction-AI.git
cd Weather-Prediction-AI
```

**Step 2: Create a virtual environment**

```bash
python -m venv venv
```

**Step 3: Activate the virtual environment**

For Windows:

```bash
venv\Scripts\activate
```

For macOS/Linux:

```bash
source venv/bin/activate
```

**Step 4: Install the required libraries**

```bash
pip install -r requirements.txt
```

## 4. How to Run the Project

Run the following commands from the main project folder, in the order shown.

### Step 1: Preprocess the Dataset (Optional)

```bash
python preprocess.py
```

This processes the original hourly weather dataset, converts it into daily observations, handles missing values, and creates the features and target variables.

The project already includes `processed_weather.csv`, so this step can be skipped if you want to use the included processed dataset.

### Step 2: Train the Machine Learning Models

```bash
python train.py
```

This trains the regression, weather-condition classification, and wet/high-humidity risk models and saves the trained models and feature information as:

- `model_reg.pkl`
- `model_clf.pkl`
- `model_precip.pkl`
- `features.pkl`

Run this step before testing or launching the application if you have regenerated the dataset or want to retrain the models.

### Step 3: Test the Models

```bash
python test.py
```

This evaluates the trained models using the test dataset and displays performance metrics. It also generates four visualizations in the `figures/` folder.

### Step 4: Perform Baseline Comparison and Error Analysis

```bash
python analysis.py
```

This performs baseline comparison, an ablation study, and error analysis. The results are saved in the `results/` folder.

### Step 5: Launch the Web Application

```bash
streamlit run app.py
```

The Streamlit application will open in your browser.

Enter today's weather information and the previous 7 days' temperatures, then click the **Predict** button to generate the forecast.

## 5. Expected Output

When the project runs successfully, the following outputs should be available:

### A. Model Training

- Trained regression models for temperature prediction.
- Trained classification models for weather-condition prediction.
- Saved model files and feature information.

### B. Model Evaluation

The testing program displays evaluation metrics, including:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)
- Accuracy
- F1-score

It also generates the following visualizations:

- `figures/figure1.png` – Actual vs. predicted temperature.
- `figures/figure2.png` – Random Forest confusion matrix.
- `figures/figure_precip_roc.png` – Wet / high-humidity risk ROC curve.
- `figures/figure3.png` – Recursive 7-day forecasting error.

### C. Analysis Results

The analysis program generates CSV reports for baseline comparisons, ablation experiments, classification performance, monthly errors, and worst prediction days. It also generates `results/figure4.png`.

### D. Streamlit Web Application

The application displays an interactive weather prediction interface. After entering the required weather information and clicking **Predict**, the user can view:

- Tomorrow's predicted temperature, weather condition, and wet/high-humidity risk.
- A 7-day temperature, weather-condition, and wet-risk forecast.
- Weather forecast cards.
- A temperature trend graph.
- A detailed forecast table.

## 6. Project Files and Folder Structure

```text
Weather-Prediction-AI/
│
├── app.py
├── preprocess.py
├── train.py
├── test.py
├── analysis.py
│
├── weatherHistory.csv
├── processed_weather.csv
│
├── model_reg.pkl
├── model_clf.pkl
├── model_precip.pkl
├── features.pkl
│
├── requirements.txt
├── README.md
├── LICENSE
├── .gitignore
│
├── figures/
│   ├── figure1.png
│   ├── figure2.png
│   ├── figure3.png
│   └── figure_precip_roc.png
│
└── results/
    ├── ablation.csv
    ├── baselines.csv
    ├── per_class_report.csv
    ├── monthly_mae.csv
    ├── worst_days.csv
    └── figure4.png
```

### Description of Main Files

| File/Folder | Purpose |
|---|---|
| `app.py` | Runs the interactive Streamlit weather prediction application. |
| `preprocess.py` | Cleans and processes hourly weather data into daily observations and creates features and targets. |
| `train.py` | Trains the regression and classification models and saves them. |
| `test.py` | Evaluates the trained models and generates performance graphs. |
| `analysis.py` | Performs baseline comparisons, ablation study, and error analysis. |
| `weatherHistory.csv` | Original historical hourly weather dataset. |
| `processed_weather.csv` | Cleaned daily weather dataset used for training and testing. |
| `model_reg.pkl` | Contains the saved temperature regression models. |
| `model_clf.pkl` | Contains the saved 3-class weather-condition classification models. |
| `model_precip.pkl` | Contains the saved binary wet / high-humidity risk classifiers. |
| `features.pkl` | Stores the 15 feature names, split index, and the label encoder. |
| `requirements.txt` | Lists all Python libraries required by the project. |
| `README.md` | Contains project information and instructions. |
| `LICENSE` | Contains the project's license information. |
| `.gitignore` | Specifies files Git should ignore. |
| `figures/` | Stores visualizations generated during model testing and analysis. |
| `results/` | Stores CSV evaluation reports and the analysis visualization. |

## 7. Machine Learning Models and Results

The project uses six Machine Learning models across three tasks (using 15 daily features after removing the constant `Loud Cover` column and non-generalizing `year`):

| Prediction Task | Main Model | Comparison Model |
|---|---|---|
| Temperature Prediction | Linear Regression | XGBoost Regressor |
| Weather Condition Prediction (3 classes) | Random Forest Classifier | XGBoost Classifier |
| Wet / High-Humidity Risk (Binary) | Random Forest Classifier | XGBoost Classifier |

### Next-Day Temperature Results

| Model | MAE (°C) | RMSE (°C) | R² |
|---|---:|---:|---:|
| Baseline: Tomorrow = Today | 1.51 | 2.05 | 0.940 |
| Linear Regression | 1.41 | 1.88 | 0.949 |
| XGBoost Regressor | 1.41 | 1.83 | 0.952 |

### Next-Day Weather Condition Results (Clear / Cloudy / Foggy)

| Model | Accuracy | Balanced Acc | Weighted F1 | Macro F1 |
|---|---:|---:|---:|---:|
| Baseline: Always Predict Cloudy | 0.858 | 0.333 | 0.792 | 0.308 |
| Random Forest (`balanced`) | 0.814 | 0.492 | 0.813 | 0.490 |
| XGBoost Classifier (`balanced`) | 0.672 | 0.620 | 0.726 | 0.475 |

### Next-Day Wet / High-Humidity Risk Results (Humidity ≥ 85% or Rain/Snow Keyword)

| Model | Accuracy | F1 Score | ROC-AUC |
|---|---:|---:|---:|
| Baseline: Majority Class (0) | 0.697 | — | — |
| Baseline: Today's Humidity ≥ 0.85 | 0.830 | 0.720 | — |
| Random Forest (`balanced`) | 0.817 | 0.698 | 0.880 |
| XGBoost Classifier (`balanced`) | 0.801 | 0.709 | 0.889 |

The recursive 7-day temperature forecast shows increasing prediction error with each forecast day (reliable for roughly the first 3 days, reaching approximately 3.88°C MAE for Linear Regression and 3.70°C MAE for XGBoost on day 7).

## 8. How the 7-Day Forecast Works

The system predicts the next day's temperature using the trained regression model. The predicted temperature is then added to the historical temperature sequence and used to calculate updated lag and rolling-mean features for the following day.

This process repeats until all seven days have been predicted. Since future humidity, wind, visibility, and pressure measurements are unavailable, these values are kept at their starting values throughout the 7-day forecast.

## 9. Limitations

- The dataset represents weather observations from Szeged, Hungary, so predictions may not be reliable for other geographical locations.
- Weather-condition classification is heavily imbalanced (~85% of days are `Cloudy`), so balanced models improve minority-class recall (`Foggy`, `Clear`) and Macro F1 while scoring lower raw accuracy than a trivial "always Cloudy" baseline.
- `weatherHistory.csv` has no rainfall-amount column and `Precip Type` is populated on ~99.5% of rows; therefore `target_next_day_rain` primarily measures high-humidity (≥85%) / wet-weather risk rather than measured rainfall volume.
- Recursive temperature prediction errors grow over longer horizons and are most useful for the first ~3 days (from day 4 onward, climatological monthly averages perform similarly or better).
- The 7-day forecast does not predict future humidity, wind, visibility, or pressure values.

## 10. Future Improvements

- Introduce a separate validation set and perform hyperparameter tuning.
- Experiment with sequence-based models such as LSTM.
- Improve classification performance for rare weather conditions.
- Extend forecasting to additional weather measurements, including humidity and pressure.

## GitHub Repository

**Project Source Code:**  
https://github.com/oshaka-33/Weather-Prediction-AI
