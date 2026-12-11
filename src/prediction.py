import numpy as np
import pandas as pd

from src.features import build_user_features, WINDOW_DAYS
from src.model import predict_ensemble


def predict(
    events,
    feature_cols,
    lr_model,
    hist_model,
    threshold=0.5,
    user_ids=None,
    cutoff="2018-11-20"
):

    # Select users
    if user_ids is None:
        user_ids = events["userId"].drop_duplicates().tolist()

    # Build features for new users
    new_features = build_user_features(
        events=events,
        cutoff=cutoff,
        user_ids=user_ids,
        window_days=WINDOW_DAYS
    )

    # Keep the same features and order as during training
    X_new = new_features.reindex(
        columns=feature_cols,
        fill_value=0
    )

    X_new = X_new.replace([np.inf, -np.inf], np.nan)

    # Predict probabilities using the ensemble
    probabilities = predict_ensemble(
        X_new,
        lr_model,
        hist_model
    )

    # Convert probabilities into binary predictions
    predictions = (probabilities >= threshold).astype(int)

    # Return results
    return pd.DataFrame({
        "userId": new_features["userId"].values,
        "churn_probability": probabilities,
        "prediction": predictions
    })
