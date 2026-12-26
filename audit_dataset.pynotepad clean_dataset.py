import pandas as pd
import numpy as np
import os

INPUT = "data/processed/brfss_2018_2021_clean.csv"
OUTPUT = "data/processed/brfss_2018_2021_final.csv"

print("Loading dataset...")

df = pd.read_csv(INPUT)

print("Original shape:", df.shape)

# 1. Age group
# Code 14 is treated as unknown/refused
df.loc[df["age_group"] == 14, "age_group"] = np.nan

# 2. Sex
df.loc[df["sex"].isin([7, 9]), "sex"] = np.nan

# 3. Smoking
df.loc[df["smoking"].isin([7, 9]), "smoking"] = np.nan

# 4. Exercise
df.loc[df["exercise"].isin([7, 9]), "exercise"] = np.nan

# 5. General health
df.loc[
    df["general_health"].isin([7, 9]),
    "general_health"
] = np.nan

# 6. Physical health days
# 88 = None (zero days)
df.loc[
    df["physical_health_days"] == 88,
    "physical_health_days"
] = 0

df.loc[
    df["physical_health_days"].isin([77, 99]),
    "physical_health_days"
] = np.nan

# 7. Mental health days
df.loc[
    df["mental_health_days"] == 88,
    "mental_health_days"
] = 0

df.loc[
    df["mental_health_days"].isin([77, 99]),
    "mental_health_days"
] = np.nan

# 8. Validate BMI
df.loc[
    ~df["bmi"].between(10, 80),
    "bmi"
] = np.nan

# 9. Remove rows missing target only
df = df.dropna(subset=["diabetes"])

# Do not remove duplicates automatically.
# Identical survey responses are not necessarily duplicate respondents.

# Save cleaned data
os.makedirs("data/processed", exist_ok=True)

df.to_csv(OUTPUT, index=False)

print("\nCLEANING COMPLETED")
print("Final shape:", df.shape)

print("\nMissing values:")
print(df.isnull().sum())

print("\nDiabetes distribution:")
print(df["diabetes"].value_counts())

print("\nYear distribution:")
print(df["year"].value_counts().sort_index())

print("\nSaved:", OUTPUT)