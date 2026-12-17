"""Métriques et graphiques légers pour la validation croisée (côté B).

Ces fonctions ne touchent pas à evaluate.py (propriété de A) et n'écrivent
aucun fichier, sauf les images demandées explicitement.
"""

import matplotlib

matplotlib.use("Agg")  # pas de fenêtre : évite les problèmes de backend sous Windows

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def compute_metrics(y_true, y_pred):
    """Renvoie un dictionnaire de métriques, sans écrire de fichier."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_macro": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
    }


def plot_confusion_matrix(y_true, y_pred, path):
    """Sauvegarde la matrice de confusion et renvoie le chemin."""
    labels = sorted(
        set(np.asarray(y_true).tolist()) | set(np.asarray(y_pred).tolist()), key=str
    )
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(8, 6))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels)
    plt.title("Matrice de confusion")
    plt.xlabel("Classe prédite")
    plt.ylabel("Classe réelle")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return str(path)


def plot_feature_importance(pipeline, feature_names, path):
    """Importances (arbres) ou coefficients (régression logistique)."""
    model = pipeline.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
    elif hasattr(model, "coef_"):
        values = np.abs(model.coef_).mean(axis=0)
    else:
        return None
    names = np.asarray(feature_names)
    if "selector" in pipeline.named_steps:
        names = names[pipeline.named_steps["selector"].get_support()]
    order = np.argsort(values)[::-1]
    plt.figure(figsize=(8, 6))
    plt.barh(names[order][::-1], values[order][::-1])
    plt.title("Importance des variables")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return str(path)