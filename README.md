# Prédiction du type de charge énergétique d'une aciérie (MLflow)

Projet du module « Statistiques et Machine Learning pour la Data », EST Tétouan, IDBI, S5, 2026/2027.
Thème : suivi des expériences et gestion du cycle de vie des modèles avec MLflow.
Équipe : binôme A et B.

## 1. Problème

Prédire la catégorie de charge (`Light_Load`, `Medium_Load`, `Maximum_Load`) d'une aciérie
à partir de mesures électriques et d'informations de calendrier. Classification multiclasse.

## 2. Données

- Steel Industry Energy Consumption, UCI Machine Learning Repository (id 851).
- Licence CC BY 4.0. DOI : https://doi.org/10.24432/C52G8C
- 35 040 lignes (une mesure toutes les 15 min, année 2018), usine DAEWOO Steel.
- Citation : V E, S., Shin, C., & Cho, Y. (2021). Steel Industry Energy Consumption [Dataset].
  UCI Machine Learning Repository. https://doi.org/10.24432/C52G8C
- `Usage_kWh` est supprimée : `Load_Type` en est dérivée, la garder rendrait la tâche triviale (fuite de données).

## 3. Méthodologie

**Découpage temporel 60 / 20 / 20 (aucun mélange)**

| Jeu | Période | Lignes | Rôle |
|---|---|---|---|
| train | 01/01 → 07/08 | 21 024 | apprentissage + validation croisée `TimeSeriesSplit(5)` |
| validation | 08/08 → 19/10 | 7 008 | comparaison et choix du modèle |
| test | 20/10 → 31/12 | 7 008 | évaluation finale, **une seule fois** |

Tout ce qui apprend des données (encodage, standardisation, sélection de variance, modèle)
est dans un `Pipeline` ajusté sur le train uniquement.

**Critère de choix du modèle (fixé avant les résultats)**

1. Candidats : Runs `baseline` et `candidate`.
2. Classement par `val_f1_macro`.
3. Un modèle plus complexe n'est retenu que si `val_f1_macro` dépasse celui de la référence
   de plus de 0,01 **et** si `cv_f1_macro_mean` n'est pas inférieur.
4. Sinon, on garde le plus simple (LogReg < Arbre < RF < GB).
5. Le jeu de test n'intervient dans aucune décision.


## 4. Expériences

16 Runs avant le modèle final : 4 modèles de base, hyperparamètres, avec/sans CO2,
NSM brut/cyclique, `class_weight`, variables retardées (lags), puis un second tour
planifié de 4 Runs (HistGradientBoosting, ExtraTrees, lags longs).
Aucun candidat ne dépasse le seuil de +0,01 : le modèle retenu est le plus simple.

**Modèle retenu** : GradientBoosting (100 arbres, learning_rate 0,1, profondeur 3),
sans CO2, NSM brut, sans lags. Enregistré sous `steel_load_type`, alias `champion`.

## 5. Résultats

| Source | F1 macro |
|---|---|
| Validation croisée (train) |  0.814 |
| Validation | 0.949 |
| **Test (une seule fois)** | **0,656** |

Accuracy test : 0,745. F1 par classe : Light 0,961, Medium 0,556, Maximum 0,450.
La confusion se concentre entre `Medium_Load` et `Maximum_Load`.
Les écarts entre périodes (CV, validation, test) sont eux-mêmes un résultat :
la performance n'est pas stable dans le temps.
Hypothèses non testées : changement de relation variables/classe en fin d'année,
absence de `Usage_kWh`.

## 6. Installation et exécution

Version de Python : 3.11.18. Versions exactes dans `requirements.txt`
(mlflow  3.18.1, scikit-learn  1.7.2) : un modèle sauvegardé avec `cloudpickle`
ne se recharge de façon fiable qu'avec les mêmes versions.

```bat
git clone -b feature/b-models-clean https://github.com/chaymae809/mlflow-steel-load.git
cd mlflow-steel-load
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
dvc pull
dvc repro
```

```bat
python src/split.py                          :: vérifier le découpage
python src/train.py                          :: 4 modèles de base
python src/experiments.py                    :: expériences supplémentaires
python src/experiments.py --group round2     :: second tour
python src/experiments.py --group final      :: modèle retenu
python src/register.py                       :: Model Registry + alias champion
python src/predict.py                        :: test final (à lancer UNE seule fois)
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Interface : http://localhost:5000

## 7. Suivi en ligne (optionnel)

Suivi DagsHub : https://dagshub.com/chaymae2006.ex/mlflow-steel-load
Il se fait avec `dagshub.init(...)` (authentification dans le navigateur). Aucun token
n'est écrit dans le code ni dans Git. La démonstration se fait en local.

## 8. Structure

```
src/  config.py data.py evaluate.py (A) | split.py pipeline.py metrics_cv.py
      train.py experiments.py register.py predict.py (B)
reports/  figures/ screenshots/
```

## 9. Limites et perspectives

- Variables résumant le niveau de consommation passée sans `Usage_kWh` courant.
- Réentraînement périodique, données d'une autre année.
- Le test reflète une seule période de 73 jours.