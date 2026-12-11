# Prediction function for raw events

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
