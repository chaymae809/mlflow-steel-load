"""Enregistrement du modèle retenu dans le Model Registry (T13)."""

import os

import mlflow
from mlflow import MlflowClient

from config import EXPERIMENT_NAME, MODEL_NAME

ALIAS = "champion"
METRIC = "val_f1_macro"

if __name__ == "__main__":
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))

    runs = mlflow.search_runs(
        experiment_names=[EXPERIMENT_NAME],
        filter_string="tags.stage = 'final'",
        order_by=["start_time DESC"],
        max_results=1,
    )
    if runs.empty:
        raise SystemExit("Aucun Run stage='final'. Lancez : python src/experiments.py --group final")

    best = runs.iloc[0]
    run_id = best["run_id"]
    print(f"Run retenu : {best['tags.mlflow.runName']} ({run_id})")
    print(f"  cv_f1_macro_mean={best['metrics.cv_f1_macro_mean']:.3f}  "
          f"{METRIC}={best[f'metrics.{METRIC}']:.3f}")

    version = mlflow.register_model(f"runs:/{run_id}/model", MODEL_NAME)

    client = MlflowClient()
    client.set_registered_model_alias(MODEL_NAME, ALIAS, version.version)
    client.set_model_version_tag(
        MODEL_NAME, version.version, "selection_criterion",
        "val_f1_macro + cv_f1_macro_mean, seuil +0.01; GB simple sans CO2 (aucun candidat au-dessus du seuil)",
    )
    client.set_model_version_tag(MODEL_NAME, version.version, "source_run_id", run_id)
    print(f"Enregistré : {MODEL_NAME} v{version.version}, alias '{ALIAS}'")