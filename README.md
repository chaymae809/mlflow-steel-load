# Steel Industry Energy Consumption — Projet MLOps

## 1. Présentation

Ce projet porte sur l'analyse de la consommation énergétique d'une industrie sidérurgique et la prédiction de la variable `Load_Type`.

Le dépôt est organisé pour séparer la préparation des données, l'analyse exploratoire, l'entraînement, l'évaluation et le suivi des expériences.

## 2. État d'avancement

### Réalisé

- Création du projet Python dans VS Code et de l'environnement virtuel `venv`.
- Installation des bibliothèques nécessaires au travail avec les données et au Machine Learning.
- Création de `src/config.py` pour centraliser les chemins, la graine aléatoire et les listes de variables.
- Création de `src/data.py` pour charger le fichier brut, normaliser les noms de colonnes, convertir la date, retirer `Usage_kWh`, trier les observations et enregistrer le fichier nettoyé.
- Génération de `data/processed/steel_clean.csv`.
- Vérification du jeu nettoyé : 35 040 lignes, 10 colonnes, aucune valeur manquante, aucun doublon de ligne et aucun doublon de date. Les dates sont triées chronologiquement.
- Préparation de `notebooks/01_eda.ipynb`. Les graphiques sont configurés pour être enregistrés dans `reports/figures/`.
- Création de `src/evaluate.py` pour calculer les métriques de classification, générer la matrice de confusion et les courbes ROC lorsque les probabilités sont disponibles, puis comparer plusieurs modèles.

### À faire

- Exécuter toutes les cellules de `notebooks/01_eda.ipynb` et interpréter les résultats.
- Vérifier les figures et tableaux générés dans `reports/`.
- Finaliser le choix des variables après l'analyse du risque de fuite de cible lié à `Usage_kWh`.
- Réaliser le feature engineering et définir une stratégie de séparation entraînement/test adaptée aux données temporelles.
- Entraîner et comparer les modèles de classification.
- Tester `src/evaluate.py` avec les prédictions des modèles.
- Mettre en place le suivi des expériences avec MLflow.
- Finaliser le versionnement des données avec DVC et configurer un stockage distant.
- Finaliser les commits et les pushs Git/DVC.
- Compléter la partie monitoring et la documentation finale.

Les éléments de la liste « À faire » ne sont pas présentés comme déjà exécutés.

## 3. Structure du projet

```text
mlflow-steel-load/
├── data/
│   ├── raw/
│   │   └── Steel_industry_data.csv
│   └── processed/
│       └── steel_clean.csv
├── notebooks/
│   └── 01_eda.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   └── evaluate.py
├── reports/
│   ├── figures/
│   └── screenshots/
├── .gitignore
├── requirements.txt
└── README.md
```

## 4. Environnement

Sous Windows PowerShell, depuis le dossier du projet :

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install pandas numpy matplotlib seaborn scikit-learn jupyter ipykernel
```

Si le projet utilise déjà un `requirements.txt`, les dépendances peuvent être installées avec :

```powershell
pip install -r requirements.txt
```

## 5. Préparation des données

Le fichier brut doit être placé ici :

```text
data/raw/Steel_industry_data.csv
```

Lancer le script depuis la racine du projet :

```powershell
python src/data.py
```

Le fichier nettoyé est enregistré ici :

```text
data/processed/steel_clean.csv
```

Le script vérifie notamment les valeurs manquantes, les doublons et la distribution de `Load_Type`.

## 6. Analyse exploratoire

Ouvrir `notebooks/01_eda.ipynb` dans VS Code et sélectionner le kernel Python associé à `venv`.

Exécuter toutes les cellules. Les graphiques sont enregistrés automatiquement dans :

```text
reports/figures/
```

Les tableaux de synthèse sont enregistrés dans `reports/`. Le dossier `reports/screenshots/` est réservé aux captures d'écran destinées au rapport ou à la présentation.

## 7. Évaluation des modèles

Après l'entraînement d'un modèle, `src/evaluate.py` peut être utilisé ainsi :

```python
from src.evaluate import evaluate_model

y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)

results = evaluate_model(
    y_true=y_test,
    y_pred=y_pred,
    model_name="RandomForest",
    output_dir="reports",
    y_proba=y_proba,
    class_labels=model.classes_,
)
```

Les probabilités doivent suivre le même ordre de classes que `class_labels`. Elles sont nécessaires pour les métriques ROC-AUC et les courbes ROC.

Pour comparer plusieurs modèles :

```python
from src.evaluate import save_comparison

comparison = save_comparison(
    [results_model_1, results_model_2],
    output_dir="reports",
)
```

Les métriques, rapports et figures sont enregistrés dans `reports/` et `reports/figures/`.

## 8. Versionnement

Git sert au versionnement du code et de la documentation. DVC sera utilisé pour suivre les jeux de données et leurs versions. La configuration d'un stockage distant DVC et les opérations `dvc push` restent à effectuer si elles ne sont pas déjà configurées.

Commandes indicatives, après installation et initialisation de DVC :

```powershell
dvc init
dvc add data/raw/Steel_industry_data.csv
dvc add data/processed/steel_clean.csv
```

Après configuration d'un remote DVC :

```powershell
dvc push
```

Les fichiers de données ne doivent pas être ajoutés directement à Git lorsque DVC en assure le suivi ; Git versionne alors les fichiers `.dvc` et les métadonnées correspondantes.

## 9. Remarque sur les résultats

Les conclusions de l'EDA, les performances des modèles et les résultats du monitoring seront ajoutés après exécution et validation des étapes correspondantes. Aucune performance de modèle n'est annoncée à ce stade.
