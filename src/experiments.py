"""Expériences supplémentaires (T12). Le test n'est JAMAIS utilisé.

Un seul facteur change à la fois par rapport au modèle de référence (GB défaut).
Jugement : val_f1_macro ET cv_f1_macro_mean (voir critère dans le README).
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)

from config import CAT_COLS, NUM_COLS, PROCESSED_DATA, SEED, TARGET
from pipeline import build_pipeline
from split import split_train_val_test
from train import run_experiment, setup_mlflow

LAG_BASE = ["Lagging_Current_Reactive_Power_kVarh", "Lagging_Current_Power_Factor"]
LAG_STEPS = [1, 4]      # il y a 15 min et il y a 1 h
LAG_LONG = [1, 4, 96]   # tour 2 : + il y a un jour
ROLL_COL = "Lagging_Current_Reactive_Power_kVarh"
ROLL_WINDOW = 4         # moyenne de la dernière heure (passé seulement)


def add_derived(df):
    """Variables déterministes : rien n'est appris. Seul le passé est utilisé."""
    df = df.copy()
    angle = 2 * np.pi * df["NSM"] / 86400
    df["NSM_sin"] = np.sin(angle)
    df["NSM_cos"] = np.cos(angle)
    for col in LAG_BASE:
        for k in sorted(set(LAG_STEPS) | set(LAG_LONG)):
            df[f"{col}_lag{k}"] = df[col].shift(k).bfill()
    # shift(1) AVANT rolling => la ligne courante est exclue
    df[f"{ROLL_COL}_roll{ROLL_WINDOW}"] = (
        df[ROLL_COL].shift(1).rolling(ROLL_WINDOW, min_periods=1).mean().bfill()
    )
    return df


def lag_cols(steps=None):
    steps = steps or LAG_STEPS
    return [f"{c}_lag{k}" for c in LAG_BASE for k in steps]


def feature_lists(use_co2=True, nsm="raw", use_lags=False, long_lags=False):
    num = [c for c in NUM_COLS if use_co2 or c != "CO2"]
    if nsm == "cyclic":
        num = [c for c in num if c != "NSM"] + ["NSM_sin", "NSM_cos"]
    if long_lags:
        num = num + lag_cols(LAG_LONG) + [f"{ROLL_COL}_roll{ROLL_WINDOW}"]
    elif use_lags:
        num = num + lag_cols()
    return num, list(CAT_COLS)


def gb(**kw):
    p = {"n_estimators": 100, "learning_rate": 0.1, "max_depth": 3}
    p.update(kw)
    return GradientBoostingClassifier(random_state=SEED, **p), p


def rf(**kw):
    p = {"n_estimators": 100, "max_depth": 10}
    p.update(kw)
    return RandomForestClassifier(random_state=SEED, n_jobs=-1, **p), p


def hgb(**kw):
    p = {"max_iter": 200, "learning_rate": 0.1}
    p.update(kw)
    return HistGradientBoostingClassifier(random_state=SEED, **p), p


def et(**kw):
    p = {"n_estimators": 200, "max_depth": 10}
    p.update(kw)
    return ExtraTreesClassifier(random_state=SEED, n_jobs=-1, **p), p


def go(name, data, model_params, tags, **feat):
    train, val = data
    model, params = model_params
    num, cat = feature_lists(**feat)
    params = {**params, "nsm_encoding": feat.get("nsm", "raw"),
              "use_lags": feat.get("use_lags", False),
              "long_lags": feat.get("long_lags", False)}
    pipe = build_pipeline(model, num, cat)
    cols = num + cat
    run_id = run_experiment(name, pipe, params, train[cols], train[TARGET],
                            val[cols], val[TARGET], tags={"stage": "candidate", **tags})
    print(f"{name:28s} run_id={run_id}")

def group_final(data):
    """Modèle retenu par le critère : GB défaut, sans CO2, NSM brut, sans lags."""
    tags = {"stage": "final",
            "criterion": "aucun candidat > +0.01 val (16 Runs); GB simple; sans CO2 (D2)"}
    go("final_gb_no_co2", data, gb(), tags, use_co2=False)

def group_hp(data):
    t = {"group": "hp"}
    go("hp_gb_depth5", data, gb(max_depth=5), t)
    go("hp_rf_depth20", data, rf(max_depth=20), t)


def group_co2(data):
    go("feat_gb_without_co2", data, gb(), {"group": "co2"}, use_co2=False)


def group_nsm(data):
    go("feat_gb_nsm_cyclic", data, gb(), {"group": "nsm"}, nsm="cyclic")


def group_cw(data):
    go("cw_rf_balanced", data, rf(class_weight="balanced"), {"group": "class_weight"})


def group_lags(data):
    go("feat_gb_lags", data, gb(), {"group": "lags"}, use_lags=True)
    go("feat_gb_lags_no_co2", data, gb(), {"group": "lags"}, use_lags=True, use_co2=False)


def group_round2(data):
    """Deuxième tour planifié : 4 Runs, pas un de plus."""
    t = {"group": "round2"}
    go("r2_hgb_default", data, hgb(), t, use_co2=False)
    go("r2_hgb_lags_no_co2", data, hgb(), t, use_lags=True, use_co2=False)
    go("r2_et_default", data, et(), t, use_co2=False)
    go("r2_gb_longlags_no_co2", data, gb(), t, long_lags=True, use_co2=False)


GROUPS = {"hp": group_hp, "co2": group_co2, "nsm": group_nsm,
          "cw": group_cw, "lags": group_lags, "round2": group_round2,
          "final": group_final}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=[*GROUPS, "all"], default="all")
    args = parser.parse_args()

    setup_mlflow()
    df = add_derived(pd.read_csv(PROCESSED_DATA, parse_dates=["date"]))
    train, val, _test = split_train_val_test(df)  # _test : non utilisé
    data = (train, val)

    if args.group == "all":
        selected = [f for k, f in GROUPS.items() if k not in ("round2", "final")]
    else:
        selected = [GROUPS[args.group]]

    for fn in selected:
        fn(data)