
import numpy as np

from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier

from skrub import TableVectorizer

# Importing models best parameters

import json
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent

with open(SRC_DIR / "best_params.json", "r") as f:
    best_params = json.load(f)

best_params_hist = best_params["hist"]
best_params_lreg = best_params["logreg"]


def train_models(X_train, y_train, best_params_lreg, best_params_hist):

    # Logistic Regression parameters
    lr_params = best_params_lreg.copy()

    if "class_weight_option" in lr_params:

        option = lr_params.pop("class_weight_option")

        if option == "none":
            lr_params["class_weight"] = None

        elif option == "balanced":
            lr_params["class_weight"] = "balanced"

        elif option == "custom":
            churn_weight = lr_params.pop("churn_weight")
            lr_params["class_weight"] = {
                0: 1.0,
                1: churn_weight
            }

    lr_params.update({
        "solver": "lbfgs",
        "l1_ratio": 0,
        "max_iter": 3000,
        "random_state": 42
    })

    # Logistic Regression
    lr_model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(**lr_params)
    )

    # HistGradientBoosting
    hist_params = best_params_hist.copy()

    hist_params.update({
        "class_weight": "balanced",
        "random_state": 67
    })

    hist_model = make_pipeline(
        TableVectorizer(),
        HistGradientBoostingClassifier(**hist_params)
    )

    # Train both models
    lr_model.fit(X_train, y_train)
    hist_model.fit(X_train, y_train)

    return lr_model, hist_model


def predict_ensemble(X, lr_model, hist_model):

    # Individual probabilities
    p_lr = lr_model.predict_proba(X)[:, 1]
    p_hist = hist_model.predict_proba(X)[:, 1]

    # Equal probability weights
    p_ensemble = 0.5 * p_lr + 0.5 * p_hist

    return p_ensemble
