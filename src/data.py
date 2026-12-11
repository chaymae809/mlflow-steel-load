
import pandas as pd
from pathlib import Path

from config import RAW_DATA, PROCESSED_DATA


def load_clean(path=RAW_DATA):

    # 1. Load raw dataset
    df = pd.read_csv(path)

    print("Original shape:", df.shape)

    # 2. Clean column names
    df.columns = (
        df.columns
        .str.strip()
        .str.replace(".", "_", regex=False)
        .str.replace("(", "", regex=False)
        .str.replace(")", "", regex=False)
    )

    # 3. Rename columns
    df = df.rename(columns={
        "CO2tCO2": "CO2"
    })

    # 4. Convert date using exact format
    df["date"] = pd.to_datetime(
        df["date"],
        format="%d/%m/%Y %H:%M",
        errors="raise"
    )

    # 5. Remove Usage_kWh
    df = df.drop(columns=["Usage_kWh"])

    # 6. Sort dates chronologically
    df = df.sort_values(
        "date",
        ascending=True
    ).reset_index(drop=True)

    # 7. Check missing values
    print("\nMissing values:")
    print(df.isnull().sum())

    # 8. Check duplicates
    print("\nDuplicates:", df.duplicated().sum())

    # 9. Check target
    print("\nTarget classes:")
    print(df["Load_Type"].value_counts())

    # 10. Display first and last rows
    print("\nFirst rows:")
    print(df.head())

    print("\nLast rows:")
    print(df.tail())

    # 11. Save cleaned dataset
    Path(PROCESSED_DATA).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(PROCESSED_DATA, index=False)

    print("\nCleaned shape:", df.shape)
    print("Saved to:", PROCESSED_DATA)

    return df


if __name__ == "__main__":
    df = load_clean()
    print("\n===== VALIDATION =====")

print("Shape:", df.shape)

print("First date:", df["date"].min())
print("Last date:", df["date"].max())

print("Dates sorted:",
      df["date"].is_monotonic_increasing)

print("Duplicated dates:",
      df["date"].duplicated().sum())

print("\nFirst 5 rows:")
print(df[["date", "NSM", "Load_Type"]].head())

print("\nLast 5 rows:")
print(df[["date", "NSM", "Load_Type"]].tail())
