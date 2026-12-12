import json
import pandas as pd
import numpy as np

from pathlib import Path

from src.model import train_models, predict_ensemble
from src.prediction import predict


# 1. Project paths

ROOT_DIR = Path(__file__).resolve().parent

PROCESSED_DIR = ROOT_DIR / "data" / "processed"
RAW_DIR = ROOT_DIR / "data" / "raw"
SRC_DIR = ROOT_DIR / "src"

THRESHOLD = 0.5


# 2. Load historical training data

training_dataset = pd.read_parquet(
    PROCESSED_DIR / "historical_user_cutoffs.parquet"
)

X_train = training_dataset.drop(
    columns=["userId", "cutoff", "churn_10d"]
)

y_train = training_dataset["churn_10d"]


# 3. Load best hyperparameters

with open(SRC_DIR / "best_params.json", "r") as f:
    best_params = json.load(f)

best_params_lreg = best_params["logreg"]
best_params_hist = best_params["hist"]


# 4. Select model features

feature_cols = [
    col for col in X_train.select_dtypes(include=np.number).columns
    if col not in ["days_since_first_event", "spanUseDay"]
]

assert len(feature_cols) == 53, (
    f"Expected 53 features, got {len(feature_cols)}"
)

X_train = X_train.reindex(columns=feature_cols)
X_train = X_train.replace([np.inf, -np.inf], np.nan)


# 5. Train models

lr_model, hist_model = train_models(
    X_train,
    y_train,
    best_params_lreg,
    best_params_hist
)


# 6. Interactive menu

if __name__ == "__main__":

    while True:

        print("\nCHURN PREDICTION")
        print("1. Predict churn for new users (from events.csv)")
        print("2. Test predictions on historical data (from train dataset)")

        choice = input("\nChoose an option (1 or 2): ").strip()

        # Check menu choice
        if choice not in ["1", "2"]:
            print("\nInvalid choice. Please enter 1 or 2.")
            continue

        # Option 1: Prediction on new users
        if choice == "1":

            events_path = RAW_DIR / "events.csv"

            if not events_path.exists():
                print(f"\nFile not found: {events_path}")
                continue

            try:
                events = pd.read_csv(events_path)

            except pd.errors.EmptyDataError:
                print("\nThe events dataset is empty.")
                continue

            if events.empty:
                print("\nThe events dataset is empty.")
                continue

            # Select cutoff
            cutoff = input(
                "\nEnter cutoff date (default: 2018-11-20): "
            ).strip()

            if cutoff == "":
                cutoff = "2018-11-20"

            # Select users (optional)
            user_input = input(
                "Enter user IDs separated by commas "
                "(leave empty for all users): "
            ).strip()

            user_ids = None

            if user_input:
                user_ids = [
                    uid.strip() for uid in user_input.split(",")
                ]

                if pd.api.types.is_numeric_dtype(events["userId"]):
                    user_ids = pd.to_numeric(user_ids).tolist()

            # Generate predictions
            predictions = predict(
                events=events,
                feature_cols=feature_cols,
                lr_model=lr_model,
                hist_model=hist_model,
                threshold=THRESHOLD,
                user_ids=user_ids,
                cutoff=cutoff
            )

            print("\nPredictions:")
            print(predictions)

            print(
                "\nPredicted churn rate:",
                f"{predictions['prediction'].mean():.2%}"
            )

            # Save predictions
            output_path = PROCESSED_DIR / "predictions.csv"

            predictions.to_csv(output_path, index=False)

            print(f"\nPredictions saved to: {output_path}")

        # Option 2: Test on historical data
        elif choice == "2":

            # Ask for test sample size
            while True:

                try:
                    test_size = int(
                        input("\nEnter the number of observations to test: ")
                    )

                    if 1 <= test_size <= len(training_dataset):
                        break

                    print(
                        f"Please enter a number between 1 "
                        f"and {len(training_dataset)}."
                    )

                except ValueError:
                    print("Invalid input. Please enter an integer.")

            # Select sample
            sample = training_dataset.sample(
                n=test_size,
                random_state=42
            )

            X_sample = sample.reindex(columns=feature_cols)
            X_sample = X_sample.replace([np.inf, -np.inf], np.nan)

            y_sample = sample["churn_10d"]

            # Generate predictions
            probabilities = predict_ensemble(
                X_sample,
                lr_model,
                hist_model
            )

            predictions = (probabilities >= THRESHOLD).astype(int)

            results = pd.DataFrame({
                "userId": sample["userId"].values,
                "actual_churn": y_sample.values,
                "churn_probability": probabilities,
                "prediction": predictions
            })

            print("\nSample predictions:")
            print(results)

        break

        print("Invalid option.")
