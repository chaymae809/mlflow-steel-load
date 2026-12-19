"""Découpage temporel train / validation / test (B).

Unique endroit qui définit les coupures. Le tableau est déjà trié par date :
les premières lignes forment le train, puis la validation, puis le test.
Aucun mélange. Le test n'est utilisé qu'une seule fois, à la toute fin.
"""

from config import TRAIN_FRAC, VAL_FRAC


def split_train_val_test(df, train_frac=TRAIN_FRAC, val_frac=VAL_FRAC):
    """Renvoie (train, val, test) dans l'ordre chronologique."""
    if not (0 < train_frac < 1 and 0 < val_frac < 1 and train_frac + val_frac < 1):
        raise ValueError("train_frac et val_frac doivent être dans ]0,1[ avec une somme < 1.")
    if not df["date"].is_monotonic_increasing:
        raise ValueError("Le tableau doit être trié par date avant le découpage.")

    n = len(df)
    i_train = int(n * train_frac)
    i_val = int(n * (train_frac + val_frac))

    train = df.iloc[:i_train]
    val = df.iloc[i_train:i_val]
    test = df.iloc[i_val:]
    return train, val, test


if __name__ == "__main__":
    import pandas as pd

    from config import PROCESSED_DATA, TARGET

    df = pd.read_csv(PROCESSED_DATA, parse_dates=["date"])
    train, val, test = split_train_val_test(df)

    print(f"Lignes : train={len(train)}, val={len(val)}, test={len(test)}, total={len(df)}")
    for nom, part in [("train", train), ("val", val), ("test", test)]:
        print(f"{nom:5s} {part['date'].min()} -> {part['date'].max()}")
    assert len(train) + len(val) + len(test) == len(df)
    assert train["date"].max() < val["date"].min() <= val["date"].max() < test["date"].min()

    print("\nRépartition des classes (%) :")
    print(
        pd.DataFrame({
            "train": train[TARGET].value_counts(normalize=True),
            "val": val[TARGET].value_counts(normalize=True),
            "test": test[TARGET].value_counts(normalize=True),
        }).mul(100).round(1)
    )
    print("\nOK : découpage chronologique sans chevauchement.")