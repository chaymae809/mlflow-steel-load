"""Pipeline scikit-learn : prétraitement + modèle (T10).

Tout ce qui apprend des données est dans le Pipeline et n'est ajusté
(fit) que sur le train, pour éviter toute fuite.
"""

from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import CAT_COLS, NUM_COLS, PROCESSED_DATA, SEED, TARGET

def build_pipeline(model, num_cols=NUM_COLS, cat_cols=CAT_COLS):
    """Renvoie un Pipeline non ajusté."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), list(num_cols)),
            (
                "cat",
                # WeekStatus -> 1 colonne 0/1 ; Day_of_week -> One-Hot (7 colonnes)
                OneHotEncoder(
                    drop="if_binary",
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                list(cat_cols),
            ),
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("selector", VarianceThreshold()),  # retire les colonnes constantes
            ("model", model),
        ]
    )

if __name__ == "__main__":
    import numpy as np
    import pandas as pd

    from split import split_train_val_test

    df = pd.read_csv(PROCESSED_DATA, parse_dates=["date"])
    train, _val, _test = split_train_val_test(df)
    features = list(NUM_COLS) + list(CAT_COLS)

    pipe = build_pipeline(LogisticRegression(max_iter=1000, random_state=SEED))
    pipe.fit(train[features], train[TARGET])

    scaler = pipe.named_steps["preprocessor"].named_transformers_["num"]
    learned = scaler.mean_[list(NUM_COLS).index("CO2")]
    train_mean = train["CO2"].mean()

    print("Colonnes après encodage :")
    print(list(pipe[:-1].get_feature_names_out()))
    print("\nMoyenne CO2 apprise par le scaler :", learned)
    print("Moyenne CO2 du train             :", train_mean)
    print("Moyenne CO2 du test (non utilisée):", _test["CO2"].mean())

    assert np.isclose(learned, train_mean), "Fuite : scaler non ajusté sur le train seul"
    print("OK : pas de fuite.")