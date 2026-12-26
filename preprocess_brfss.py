import pyreadstat
import pandas as pd
import numpy as np
from pathlib import Path

SOURCE = Path("data/raw/LLCP2021.XPT")
OUTPUT = Path("data/processed/brfss2021_clean.csv")
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

columns = [
    "DIABETE4", "_AGEG5YR", "SEXVAR", "_BMI5",
    "_RFHYPE6", "_CHOLCH3", "SMOKE100",
    "EXERANY2", "GENHLTH", "PHYSHLTH",
    "MENTHLTH", "_LLCPWT", "_STSTR", "_PSU"
]

df, meta = pyreadstat.read_xport(str(SOURCE), usecols=columns)

print("Original records:", len(df))

# Target: retain only clear Yes (1) and No (3)
df = df[df["DIABETE4"].isin([1, 3])].copy()
df["diabetes"] = df["DIABETE4"].map({1: 1, 3: 0})

# BMI: stored as BMI multiplied by 100
df["bmi"] = df["_BMI5"] / 100

# Convert special missing codes
df["physical_health_days"] = df["PHYSHLTH"].replace({88: 0, 77: np.nan, 99: np.nan})
df["mental_health_days"] = df["MENTHLTH"].replace({88: 0, 77: np.nan, 99: np.nan})

# Recode other variables with documented special codes
df["smoking"] = df["SMOKE100"].replace({7: np.nan, 9: np.nan})
df["exercise"] = df["EXERANY2"].replace({7: np.nan, 9: np.nan})
df["general_health"] = df["GENHLTH"].replace({7: np.nan, 9: np.nan})

# BMI special values
df.loc[df["_BMI5"].isin([0, 9999]), "bmi"] = np.nan

# Keep original categorical codes for documented interpretation
df["age_group"] = df["_AGEG5YR"]
df["sex"] = df["SEXVAR"]
df["high_blood_pressure"] = df["_RFHYPE6"]
df["cholesterol_check"] = df["_CHOLCH3"]

features = [
    "diabetes", "age_group", "sex", "bmi",
    "high_blood_pressure", "cholesterol_check",
    "smoking", "exercise", "general_health",
    "physical_health_days", "mental_health_days",
    "_LLCPWT", "_STSTR", "_PSU"
]

clean = df[features].copy()

print("Records after target filtering:", len(clean))
print("\nTarget distribution:")
print(clean["diabetes"].value_counts())
print("\nMissing values:")
print(clean.isna().sum())

clean.to_csv(OUTPUT, index=False)
print("\nSaved:", OUTPUT)
print("Final shape:", clean.shape)
