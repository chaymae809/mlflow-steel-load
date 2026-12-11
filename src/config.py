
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
