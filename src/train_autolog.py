"""T6 - Comparaison du suivi MLflow manuel et automatique (scikit-learn autolog).

Ce script entraîne un seul modèle, sur le même découpage train/validation
que le Run manuel final. Le jeu de test n'est jamais utilisé ici.
"""

import os
import tempfile

import mlflow
import mlflow.sklearn
import pandas as pd

from config import (
    CAT_COLS,
    EXPERIMENT_NAME,
    NUM_COLS,
    PROCESSED_DATA,
    TARGET,
)
from metrics_cv import compute_metrics, plot_confusion_matrix
from pipeline import build_pipeline
from split import split_train_val_test
from train import get_baseline_models


def main():
    # Même serveur / expérience que train.py et experiments.py.
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)

    # Active le suivi automatique des modèles scikit-learn.
    # Les paramètres du modèle, le modèle entraîné et les infos de fit
    # seront enregistrés automatiquement par MLflow.
    mlflow.sklearn.autolog(
        log_models=True,
        log_input_examples=False,
        log_model_signatures=False,
        log_datasets=True,
        silent=False,
    )

    # Même dataset et même découpage temporel que le suivi manuel.
    df = pd.read_csv(PROCESSED_DATA, parse_dates=["date"])
    train, val, _test = split_train_val_test(df)

    # Le modèle final du projet est GradientBoosting sans CO2.
    num_cols = [column for column in NUM_COLS if column != "CO2"]
    feature_cols = num_cols + list(CAT_COLS)
    X_train = train[feature_cols]
    y_train = train[TARGET]
    X_val = val[feature_cols]
    y_val = val[TARGET]

    # Même famille et mêmes paramètres par défaut que final_gb_no_co2.
    model, model_params = get_baseline_models()["gradient_boosting"]
    pipeline = build_pipeline(model, num_cols=num_cols, cat_cols=CAT_COLS)

    with mlflow.start_run(run_name="autolog_final_gb_no_co2") as run:
        # Informations personnalisées que l'autolog ne connaît pas forcément.
        mlflow.set_tags(
            {
                "stage": "autolog",
                "tracking_method": "sklearn_autolog",
                "comparison_with": "final_gb_no_co2",
            }
        )
        mlflow.log_param("features", ",".join(feature_cols))
        mlflow.log_param("target", TARGET)
        mlflow.log_param("n_train", len(X_train))
        mlflow.log_param("n_val", len(X_val))
        mlflow.log_param("excluded_feature", "CO2")

        # À partir de ce fit, MLflow sklearn autolog enregistre automatiquement.
        pipeline.fit(X_train, y_train)

        # Évaluation validation ajoutée manuellement pour compléter l'autolog.
        # On n'utilise surtout pas le jeu de test dans ce script.
        predictions = pipeline.predict(X_val)
        validation_metrics = compute_metrics(y_val, predictions)
        mlflow.log_metrics(
            {f"val_{name}": value for name, value in validation_metrics.items()}
        )

        # Matrice de confusion personnalisée : artifact complémentaire.
        with tempfile.TemporaryDirectory() as temp_dir:
            figure_path = os.path.join(temp_dir, "confusion_matrix_val.png")
            plot_confusion_matrix(y_val, predictions, figure_path)
            mlflow.log_artifact(figure_path, artifact_path="figures")

        print("\nRun autolog terminé")
        print("run_id:", run.info.run_id)
        print("validation:", validation_metrics)
        print("Ouvre MLflow UI pour comparer ce Run à final_gb_no_co2.")


if __name__ == "__main__":
    main()
