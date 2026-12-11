# Music Streaming Churn Prediction

Predicting whether a user will cancel their subscription to a music streaming service **within the next 10 days**, using historical listening and platform-interaction logs.

This project was developed for the **2026–2027 Data Science & AI for Business Kaggle competition**.

## Approach

Our workflow combines exploratory data analysis, feature engineering, model comparison, and hyperparameter optimization.

- **Data preprocessing:** Event-level logs are aggregated into user-level observations at three historical cutoffs (October 21, October 31, and November 10, 2018), yielding **46,258 labeled observations**. Only information available before each cutoff is used for prediction.
- **Feature engineering:** We construct **55 numerical features** capturing listening activity, user feedback, subscription status, session behavior, and historical engagement. Our initial Logistic Regression baseline uses 25 features.
- **Model selection:** We compare Logistic Regression, Decision Tree, LightGBM, XGBoost, and HistGradientBoosting. Training and validation sets contain distinct users to prevent data leakage.
- **Final model:** An equal-weight probability ensemble combining tuned **Logistic Regression and HistGradientBoosting**, using **53 features** after excluding two temporal variables exhibiting substantial train–test distribution differences.

The competition metric is **balanced accuracy**, which accounts for the strong class imbalance.

## Results

| Model | Features | Kaggle balanced accuracy |
|---|---:|---:|
| Initial Logistic Regression baseline | 25 | 0.61488 |
| Logistic Regression after feature engineering | 55 | 0.65693 |
| **Selected LR + HistGradientBoosting ensemble** | **53** | **0.67005** |

The notebooks provide further details on local validation, model comparisons, and hyperparameter tuning.

## Repository Structure

```text
.
├── Notebooks/
│   ├── 01_EDA.ipynb              # Exploratory data analysis
│   ├── 02_Preprocessing.ipynb    # Target construction and feature engineering
│   ├── 03_Baseline.ipynb         # Logistic Regression with 25 features
│   ├── 04_Model_selection.ipynb  # Model comparison and hyperparameter tuning
│   └── 05_Model_test_set.ipynb   # Kaggle predictions and submissions
├── src/
│   ├── features.py              # Feature generation
│   ├── model.py                 # Model pipeline
│   ├── prediction.py            # Predictions per model
│   └── best_params.json         # Selected hyperparameters
├── data/
│   ├── raw/                     # Original event logs
│   └── processed/               # Generated datasets and predictions
├── main.py                      # Interactive prediction interface
├── requirements.txt
└── README.md
```

## Installation

Clone the repository and install the required dependencies:

```bash
git clone https://github.com/Hugo361/Churn_Prediction_26-27_DSAIB.git
cd Churn_Prediction_26-27_DSAIB
python -m pip install -r requirements.txt
```

Before running the application, ensure that `data/processed/historical_user_cutoffs.parquet` and `src/best_params.json` are available.

To regenerate the processed datasets, place `train.parquet` and `test.parquet` in `data/raw/` and execute `Notebooks/02_Preprocessing.ipynb`.

*Note: The requirements file covers the command-line application. Running all research notebooks requires additional packages for visualization, gradient boosting, Optuna, and Jupyter.*

## Usage

Launch the interactive prediction interface:

```bash
python main.py
```

Two options are available:

**Option 1 — Predict from new event logs**

Place an event-level dataset matching the original schema in `data/raw/events.csv`. Select a prediction cutoff and optionally specify user IDs.

Predictions are saved to `data/processed/predictions.csv`, containing user IDs, churn probabilities, and binary predictions.

**Option 2 — Test on historical observations**

Select a number of user–cutoff observations from the processed training dataset and display their actual churn labels alongside model predictions.

This option demonstrates that the pipeline runs correctly; it is **not an independent evaluation**, since these observations belong to the training dataset.

The application trains the final ensemble using the historical processed data when launched.

## Limitations

User behavior differs across historical periods and between training and Kaggle test populations. Consequently, improvements in local validation do not always translate into better Kaggle performance.

The notebooks document the validation strategies and feature-selection experiments used to investigate these differences.