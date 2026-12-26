import pandas as pd

df = pd.read_csv("data/processed/brfss2021_clean.csv")

columns = [
    "age_group", "sex", "bmi",
    "high_blood_pressure", "cholesterol_check",
    "smoking", "exercise", "general_health",
    "physical_health_days", "mental_health_days"
]

print("DATASET SHAPE:", df.shape)

for col in columns:
    print("\n", col)
    print(df[col].value_counts(dropna=False).sort_index())

print("\nTARGET PERCENTAGE:")
print(df["diabetes"].value_counts(normalize=True) * 100)

print("\nBMI RANGE:")
print(df["bmi"].describe())

print("\nDUPLICATE ROWS:", df.duplicated().sum())
