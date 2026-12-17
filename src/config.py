
from pathlib import Path

# Reproducibility
SEED = 42

# Project paths
ROOT_DIR = Path(__file__).resolve().parent.parent

RAW_DATA = ROOT_DIR / "data" / "raw" / "Steel_industry_data.csv"

PROCESSED_DATA = (
    ROOT_DIR / "data" / "processed" / "steel_clean.csv"
)

# Target
TARGET = "Load_Type"

# Columns
NUM_COLS = [
    "Lagging_Current_Reactive_Power_kVarh",
    "Leading_Current_Reactive_Power_kVarh",
    "CO2",
    "Lagging_Current_Power_Factor",
    "Leading_Current_Power_Factor",
    "NSM"
]

CAT_COLS = [
    "WeekStatus",
    "Day_of_week"
]


# --- Découpage temporel 60 / 20 / 20 (train / validation / test) ---
TRAIN_FRAC = 0.6
VAL_FRAC = 0.2   # le test = le reste (0.2)

# --- MLflow ---
EXPERIMENT_NAME = "steel_load_type"
MODEL_NAME = "steel_load_type"
N_SPLITS = 5     # TimeSeriesSplit, uniquement à l'intérieur du train