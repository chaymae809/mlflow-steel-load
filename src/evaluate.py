"""Métriques et graphiques d'évaluation pour les modèles de classification."""

from pathlib import Path
import json
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    auc,
)
from sklearn.preprocessing import label_binarize


def _filename(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")


def evaluate_model(
    y_true,
    y_pred,
    model_name="model",
    output_dir="reports",
    y_proba=None,
    class_labels=None,
):
    """Calcule les métriques et enregistre les rapports et figures."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.size == 0 or len(y_true) != len(y_pred):
        raise ValueError("y_true et y_pred doivent être non vides et de même longueur.")

    labels = (
        list(class_labels)
        if class_labels is not None
        else sorted(set(y_true.tolist()) | set(y_pred.tolist()), key=str)
    )

    metrics = {
        "model": str(model_name),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "precision_weighted": float(
            precision_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "recall_weighted": float(
            recall_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "f1_weighted": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
    }

    output_dir = Path(output_dir)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_file = _filename(model_name)

    report = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    report_path = output_dir / f"{model_file}_classification_report.csv"
    pd.DataFrame(report).T.to_csv(report_path)

    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
    )
    plt.title(f"Matrice de confusion — {model_name}")
    plt.xlabel("Classe prédite")
    plt.ylabel("Classe réelle")
    plt.tight_layout()
    matrix_path = figures_dir / f"{model_file}_confusion_matrix.png"
    plt.savefig(matrix_path, dpi=150, bbox_inches="tight")
    plt.close()
    metrics["confusion_matrix_figure"] = str(matrix_path)

    if y_proba is not None:
        y_proba = np.asarray(y_proba)
        if y_proba.ndim != 2 or y_proba.shape != (len(y_true), len(labels)):
            raise ValueError(
                "y_proba doit avoir la forme (n_samples, n_classes) "
                "et suivre l'ordre de class_labels."
            )

        try:
            metrics["roc_auc_ovr_macro"] = float(
                roc_auc_score(
                    y_true,
                    y_proba,
                    labels=labels,
                    multi_class="ovr",
                    average="macro",
                )
            )
            metrics["roc_auc_ovr_weighted"] = float(
                roc_auc_score(
                    y_true,
                    y_proba,
                    labels=labels,
                    multi_class="ovr",
                    average="weighted",
                )
            )
        except ValueError as error:
            metrics["roc_auc_note"] = str(error)

        binary_labels = label_binarize(y_true, classes=labels)
        plt.figure(figsize=(8, 6))
        curve_created = False

        for index, label in enumerate(labels):
            if len(np.unique(binary_labels[:, index])) < 2:
                continue
            false_positive_rate, true_positive_rate, _ = roc_curve(
                binary_labels[:, index], y_proba[:, index]
            )
            class_auc = auc(false_positive_rate, true_positive_rate)
            plt.plot(
                false_positive_rate,
                true_positive_rate,
                label=f"{label} (AUC = {class_auc:.3f})",
            )
            curve_created = True

        if curve_created:
            plt.plot([0, 1], [0, 1], "--", label="Référence aléatoire")
            plt.title(f"Courbes ROC One-vs-Rest — {model_name}")
            plt.xlabel("Taux de faux positifs")
            plt.ylabel("Taux de vrais positifs")
            plt.legend(loc="lower right")
            plt.tight_layout()
            roc_path = figures_dir / f"{model_file}_roc_ovr.png"
            plt.savefig(roc_path, dpi=150, bbox_inches="tight")
            metrics["roc_figure"] = str(roc_path)
        plt.close()

    metrics_path = output_dir / f"{model_file}_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4, ensure_ascii=False)

    print(f"Évaluation terminée : {model_name}")
    print(f"Rapport : {report_path}")
    print(f"Métriques : {metrics_path}")
    return metrics


def save_comparison(metrics_list, output_dir="reports"):
    """Enregistre un tableau et un graphique comparatifs des modèles."""
    if not metrics_list:
        raise ValueError("La liste des résultats est vide.")

    output_dir = Path(output_dir)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    comparison = pd.DataFrame(metrics_list)
    comparison_path = output_dir / "model_comparison.csv"
    comparison.to_csv(comparison_path, index=False)

    score_columns = [
        column
        for column in ["accuracy", "balanced_accuracy", "f1_macro", "f1_weighted"]
        if column in comparison.columns
    ]

    if score_columns:
        comparison.set_index("model")[score_columns].plot(
            kind="bar", figsize=(11, 6)
        )
        plt.title("Comparaison des modèles")
        plt.xlabel("Modèle")
        plt.ylabel("Score")
        plt.ylim(0, 1)
        plt.xticks(rotation=20)
        plt.tight_layout()
        plt.savefig(
            figures_dir / "models_comparison.png",
            dpi=150,
            bbox_inches="tight",
        )
        plt.close()

    print(f"Comparaison enregistrée : {comparison_path}")
    return comparison
