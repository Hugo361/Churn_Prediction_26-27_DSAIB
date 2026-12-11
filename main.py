import json
import pandas as pd
import numpy as np

from pathlib import Path

from src.features import build_user_features, WINDOW_DAYS
from src.model import train_models, predict_ensemble


# 1. Project paths

ROOT_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = ROOT_DIR / "data" / "processed"
RAW_DIR = ROOT_DIR / "data" / "raw"

# Fixed prediction threshold
THRESHOLD = 0.5


# 2. Load historical training data and best parameters

training_dataset = pd.read_parquet(
    PROCESSED_DIR / "historical_user_cutoffs.parquet"
)

with open(ROOT_DIR / "src" / "best_params.json", "r") as f:
    best_params = json.load(f)

best_params_lreg = best_params["logreg"]
best_params_hist = best_params["hist"]


# 3. Select the 53 features used during training

excluded_features = [
    "days_since_first_event",
    "spanUseDay"
]

feature_cols = [
    col for col in training_dataset
    .drop(columns=["userId", "cutoff", "churn_10d"])
    .select_dtypes(include=np.number)
    .columns
    if col not in excluded_features
]

assert len(feature_cols) == 53


# 4. Train the ensemble on all historical data

X_train = training_dataset[feature_cols].replace(
    [np.inf, -np.inf], np.nan
)

y_train = training_dataset["churn_10d"].astype(int)

lr_model, hist_model = train_models(
    X_train,
    y_train,
    best_params_lreg,
    best_params_hist
)


# 5. Prediction function for raw events

def predict(events, user_ids=None, cutoff="2018-11-20"):

    # Select users
    if user_ids is None:
        user_ids = events["userId"].drop_duplicates().tolist()

    # Feature engineering
    new_features = build_user_features(
        events=events,
        cutoff=cutoff,
        user_ids=user_ids,
        window_days=WINDOW_DAYS
    )

    # Keep exactly the same 53 features
    X_new = new_features.reindex(
        columns=feature_cols,
        fill_value=0
    )

    X_new = X_new.replace(
        [np.inf, -np.inf], np.nan
    )

    # Ensemble probabilities
    probabilities = predict_ensemble(
        X_new,
        lr_model,
        hist_model
    )

    # Binary predictions with fixed threshold = 0.5
    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    return pd.DataFrame({
        "userId": new_features["userId"],
        "churn_probability": probabilities,
        "prediction": predictions
    })


# 6. Run the pipeline

if __name__ == "__main__":

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    while True:

        print("\n========== CHURN PREDICTION ==========")
        print("1. Predict from events.csv")
        print("2. Test on a sample of the training dataset")

        choice = input("\nChoose an option (1 or 2): ").strip()

        # OPTION 1: Prediction from raw events

        if choice == "1":

            events_path = RAW_DIR / "events.csv"

            # Check that the file exists
            if not events_path.is_file():
                print("\nERROR: events.csv does not exist.")
                print("Please add the raw events dataset to data/raw/")
                continue

            # Load the CSV and handle an empty file
            try:
                events = pd.read_csv(events_path)

            except pd.errors.EmptyDataError:
                print("\nERROR: events.csv is empty.")
                print("Please provide the raw events dataset.")
                continue

            # Check that the CSV contains data rows
            if events.empty:
                print("\nERROR: events.csv contains no data rows.")
                print("Please provide the raw events dataset.")
                continue

            print("\nEvents dataset loaded successfully.")
            print("Shape:", events.shape)
            print(events.head())

            # Manual input: cutoff date
            cutoff = input(
                "\nEnter cutoff date [2018-11-20]: "
            ).strip() or "2018-11-20"

            # Manual input: user IDs
            user_ids_input = input(
                "Enter user IDs separated by commas "
                "(leave empty for all users): "
            ).strip()

            user_ids = None

            if user_ids_input:
                user_ids = [
                    x.strip() for x in user_ids_input.split(",")
                ]

                if pd.api.types.is_numeric_dtype(events["userId"]):
                    user_ids = pd.to_numeric(
                        pd.Series(user_ids)
                    ).tolist()

            # Generate predictions
            predictions = predict(
                events,
                user_ids=user_ids,
                cutoff=cutoff
            )

            print("\nPrediction threshold:", THRESHOLD)
            print("\nSample predictions:")
            print(predictions.head())

            print(
                "\nPredicted churn rate:",
                predictions["prediction"].mean()
            )

            # Save predictions
            predictions.to_csv(
                PROCESSED_DIR / "predictions.csv",
                index=False
            )

            print("\nPredictions saved to data/processed/predictions.csv")

            break

        # OPTION 2: Test on a sample of training data

        elif choice == "2":

            # Keep asking until a valid sample size is entered
            while True:

                n_input = input(
                    "\nNumber of rows to sample: "
                ).strip()

                try:
                    n = int(n_input) if n_input else 5

                    if n <= 0:
                        print("ERROR: Enter a positive integer.")
                        continue

                    break

                except ValueError:
                    print("ERROR: Please enter a valid integer.")

            sample = training_dataset.sample(
                n=min(n, len(training_dataset)),
                random_state=42
            )

            X_sample = sample[feature_cols].replace(
                [np.inf, -np.inf], np.nan
            )

            # Ensemble probabilities
            probabilities = predict_ensemble(
                X_sample,
                lr_model,
                hist_model
            )

            # Binary predictions with threshold = 0.5
            predictions = (
                probabilities >= THRESHOLD
            ).astype(int)

            sample_predictions = pd.DataFrame({
                "userId": sample["userId"].values,
                "cutoff": sample["cutoff"].values,
                "actual_churn": sample["churn_10d"].values,
                "churn_probability": probabilities,
                "prediction": predictions
            })

            print("\nPrediction threshold:", THRESHOLD)
            print("\nSample predictions:")
            print(sample_predictions)

            print("\nTest completed")

            break

        # INVALID MENU CHOICE

        else:
            print("\nERROR: Invalid choice. Please enter 1 or 2.")
