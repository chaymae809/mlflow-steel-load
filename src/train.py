"""Entraînement, CV temporelle sur le train, évaluation sur validation (T11).

Le jeu de test n'est JAMAIS utilisé ici.
"""

import os
import tempfile

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.tree import DecisionTreeClassifier

from config import (
    CAT_COLS,
    EXPERIMENT_NAME,
    N_SPLITS,
    NUM_COLS,
    PROCESSED_DATA,
    SEED,
    TARGET,
)
from metrics_cv import compute_metrics, plot_confusion_matrix
from pipeline import build_pipeline
from split import split_train_val_test


def setup_mlflow():
    """URI de suivi : variable d'environnement, sinon SQLite local."""
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(EXPERIMENT_NAME)


def cross_validate_temporal(pipe, X_tr, y_tr, n_splits=N_SPLITS):
    """CV temporelle à l'intérieur du train."""
    tscv = TimeSeriesSplit(n_splits=n_splits)
    val_scores, train_scores = [], []
    for tr_idx, va_idx in tscv.split(X_tr):
        fold_pipe = clone(pipe)
        fold_pipe.fit(X_tr.iloc[tr_idx], y_tr.iloc[tr_idx])
        val_scores.append(
            compute_metrics(y_tr.iloc[va_idx], fold_pipe.predict(X_tr.iloc[va_idx]))
        )
        train_scores.append(
            compute_metrics(y_tr.iloc[tr_idx], fold_pipe.predict(X_tr.iloc[tr_idx]))
        )
    return val_scores, train_scores


def run_experiment(name, pipe, params, X_tr, y_tr, X_val, y_val, tags=None):
    """Un Run MLflow complet. Renvoie le run_id."""
    with mlflow.start_run(run_name=name) as run:
        # --- paramètres ---
        mlflow.log_param("model", pipe.named_steps["model"].__class__.__name__)
        mlflow.log_params(params)
        mlflow.log_param("n_splits", N_SPLITS)
        mlflow.log_param("seed", SEED)
        mlflow.log_param("features", ",".join(X_tr.columns))
        mlflow.log_param("use_co2", "CO2" in X_tr.columns)
        mlflow.log_param("n_train", len(X_tr))
        mlflow.log_param("n_val", len(X_val))
        if tags:
            mlflow.set_tags(tags)

        # --- CV temporelle (dans le train) ---
        val_scores, train_scores = cross_validate_temporal(pipe, X_tr, y_tr)
        for key in val_scores[0]:
            v = [s[key] for s in val_scores]
            t = [s[key] for s in train_scores]
            mlflow.log_metric(f"cv_{key}_mean", float(np.mean(v)))
            mlflow.log_metric(f"cv_{key}_std", float(np.std(v)))
            mlflow.log_metric(f"cv_train_{key}_mean", float(np.mean(t)))

        # --- ajustement final sur tout le train ---
        pipe.fit(X_tr, y_tr)

        # --- évaluation sur la VALIDATION (jamais le test) ---
        pred_val = pipe.predict(X_val)
        for key, value in compute_metrics(y_val, pred_val).items():
            mlflow.log_metric(f"val_{key}", value)

        with tempfile.TemporaryDirectory() as tmp:
            path = plot_confusion_matrix(
                y_val, pred_val, os.path.join(tmp, "confusion_matrix_val.png")
            )
            mlflow.log_artifact(path, artifact_path="figures")

        # --- modèle avec signature (entiers -> float64) ---
        sample = X_tr.head(100).astype(
            {c: "float64" for c in X_tr.select_dtypes("int").columns}
        )
        signature = infer_signature(sample, pipe.predict(sample))
        mlflow.sklearn.log_model(
            pipe,
            name="model",
            signature=signature,
            serialization_format="cloudpickle",
        )
        return run.info.run_id


def get_baseline_models():
    return {
        "logreg": (
            LogisticRegression(max_iter=1000, random_state=SEED),
            {"max_iter": 1000},
        ),
        "decision_tree": (
            DecisionTreeClassifier(max_depth=10, random_state=SEED),
            {"max_depth": 10},
        ),
        "random_forest": (
            RandomForestClassifier(n_estimators=100, max_depth=10, random_state=SEED, n_jobs=-1),
            {"n_estimators": 100, "max_depth": 10},
        ),
        "gradient_boosting": (
            GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, random_state=SEED),
            {"n_estimators": 100, "learning_rate": 0.1},
        ),
    }


if __name__ == "__main__":
    setup_mlflow()

    df = pd.read_csv(PROCESSED_DATA, parse_dates=["date"])
    train, val, _test = split_train_val_test(df)  # _test : non utilisé

    features = list(NUM_COLS) + list(CAT_COLS)
    X_tr, y_tr = train[features], train[TARGET]
    X_val, y_val = val[features], val[TARGET]

    for name, (model, params) in get_baseline_models().items():
        pipe = build_pipeline(model)
        run_id = run_experiment(
            f"baseline_{name}", pipe, params, X_tr, y_tr, X_val, y_val,
            tags={"stage": "baseline"},
        )
        print(f"{name:20s} run_id={run_id}")