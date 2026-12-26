import pandas as pd

file = "data/processed/brfss_2018_2021_clean.csv"

df = pd.read_csv(file)

columns = [
    "diabetes",
    "age_group",
    "bmi",
    "sex",
    "smoking",
    "exercise",
    "general_health",
    "physical_health_days",
    "mental_health_days"
]

print("\nDATASET SIZE")
print(df.shape)

for col in columns:
    print("\n" + "=" * 45)
    print("COLUMN:", col)
    print(df[col].value_counts(dropna=False).sort_index())

print("\nMISSING VALUES")
print(df.isnull().sum())

print("\nDUPLICATE ROWS")
print(df.duplicated().sum())

print("\nDIABETES BY YEAR")
print(pd.crosstab(df["year"], df["diabetes"]))

print("\nBMI SUMMARY")
print(df["bmi"].describe())

print("\nAUDIT COMPLETED")