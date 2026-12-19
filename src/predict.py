"""Évaluation finale du modèle champion sur le TEST (T14). À lancer UNE seule fois."""

import os

import mlflow
import pandas as pd

from config import CAT_COLS, MODEL_NAME, NUM_COLS, PROCESSED_DATA, TARGET
from evaluate import evaluate_model
from split import split_train_val_test

MODEL_URI = f"models:/{MODEL_NAME}@champion"

if __name__ == "__main__":
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))

    model = mlflow.pyfunc.load_model(MODEL_URI)
    print("Modèle chargé :", MODEL_URI)

    df = pd.read_csv(PROCESSED_DATA, parse_dates=["date"])
    _train, _val, test = split_train_val_test(df)

    # Modèle final : sans CO2, NSM brut, sans lags
    features = [c for c in NUM_COLS if c != "CO2"] + list(CAT_COLS)
    X_test, y_test = test[features].copy(), test[TARGET]

    # Même type que la signature (entiers -> float64), les valeurs ne changent pas
    int_cols = X_test.select_dtypes("int").columns
    X_test[int_cols] = X_test[int_cols].astype("float64")

    y_pred = model.predict(X_test)
    metrics = evaluate_model(
        y_test, y_pred, model_name="champion_test", output_dir="reports",
        class_labels=sorted(df[TARGET].unique()),
    )
    print("\n=== Test final (utilisé une seule fois) ===")
    for k in ("accuracy", "f1_macro", "precision_macro", "recall_macro"):
        print(f"{k:16s} {metrics[k]:.3f}")

    new_rows = X_test.sample(5, random_state=42)
    print("\nNouvelles lignes -> classes prédites :")
    print(pd.DataFrame({"prediction": model.predict(new_rows),
                        "reelle": y_test.loc[new_rows.index]}).to_string())

    # Entrée invalide : colonne manquante => erreur claire
    try:
        model.predict(X_test.head(3).drop(columns=["NSM"]))
    except Exception as e:
        print("\nEntrée invalide refusée (attendu) :", str(e).splitlines()[0])