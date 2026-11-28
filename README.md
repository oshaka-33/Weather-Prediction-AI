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

This trains the regression and classification models and saves the trained models and feature information as:

- `model_reg.pkl`
- `model_clf.pkl`
- `features.pkl`

Run this step before testing or launching the application if you have regenerated the dataset or want to retrain the models.

### Step 3: Test the Models

```bash
python test.py
```

This evaluates the trained models using the test dataset and displays performance metrics. It also generates three visualizations in the `figures/` folder.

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
- `figures/figure3.png` – Recursive 7-day forecasting error.

### C. Analysis Results

The analysis program generates CSV reports for baseline comparisons, ablation experiments, classification performance, monthly errors, and worst prediction days. It also generates `results/figure4.png`.

### D. Streamlit Web Application

The application displays an interactive weather prediction interface. After entering the required weather information and clicking **Predict**, the user can view:

- Tomorrow's predicted temperature and weather condition.
- A 7-day temperature and weather-condition forecast.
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
│   └── figure4.png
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
| `model_clf.pkl` | Contains the saved weather-condition classification models. |
| `features.pkl` | Stores feature information and the label encoder. |
| `requirements.txt` | Lists all Python libraries required by the project. |
| `README.md` | Contains project information and instructions. |
| `LICENSE` | Contains the project's license information. |
| `.gitignore` | Specifies files Git should ignore. |
| `figures/` | Stores visualizations generated during model testing and analysis. |
| `results/` | Stores CSV evaluation reports and the analysis visualization. |

## 7. Machine Learning Models and Results

The project uses four Machine Learning models:

| Prediction Task | Main Model | Comparison Model |
|---|---|---|
| Temperature Prediction | Linear Regression | XGBoost Regressor |
| Weather Condition Prediction | Random Forest Classifier | XGBoost Classifier |

### Next-Day Temperature Results

| Model | MAE (°C) | RMSE (°C) | R² |
|---|---:|---:|---:|
| Baseline: Tomorrow = Today | 1.51 | 2.05 | 0.940 |
| Linear Regression | 1.41 | 1.88 | 0.949 |
| XGBoost Regressor | 1.41 | 1.82 | 0.952 |

### Next-Day Weather Condition Results

| Model | Accuracy | Weighted F1 |
|---|---:|---:|
| Baseline: Always Partly Cloudy | 0.304 | 0.142 |
| Random Forest | 0.444 | 0.415 |
| XGBoost Classifier | 0.469 | 0.448 |

The recursive 7-day temperature forecast shows increasing prediction error with each forecast day, reaching approximately 3.8°C MAE on day 7.

## 8. How the 7-Day Forecast Works

The system predicts the next day's temperature using the trained regression model. The predicted temperature is then added to the historical temperature sequence and used to calculate updated lag and rolling-mean features for the following day.

This process repeats until all seven days have been predicted. Since future humidity, wind, visibility, and pressure measurements are unavailable, these values are kept at their starting values throughout the 7-day forecast.

## 9. Limitations

- The dataset represents weather observations from Szeged, Hungary, so predictions may not be reliable for other geographical locations.
- Weather-condition classification is challenging because the dataset contains 13 classes, with some classes having very few examples.
- Temperature prediction errors increase over longer forecast periods.
- The 7-day forecast does not predict future humidity, wind, visibility, or pressure values.

## 10. Future Improvements

- Introduce a separate validation set and perform hyperparameter tuning.
- Experiment with sequence-based models such as LSTM.
- Improve classification performance for rare weather conditions.
- Extend forecasting to additional weather measurements, including humidity and pressure.

## GitHub Repository

**Project Source Code:**  
https://github.com/oshaka-33/Weather-Prediction-AI
