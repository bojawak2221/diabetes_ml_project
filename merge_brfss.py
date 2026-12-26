import pandas as pd
import os

FILES = {
    2018: ("data/raw/LLCP2018.XPT", "DIABETE3", "SEX1"),
    2019: ("data/raw/LLCP2019.XPT", "DIABETE4", "SEXVAR"),
    2020: ("data/raw/LLCP2020.XPT", "DIABETE4", "SEXVAR"),
    2021: ("data/raw/LLCP2021.XPT", "DIABETE4", "SEXVAR")
}

OUTPUT = "data/processed/brfss_2018_2021_clean.csv"

features = [
    "diabetes", "age_group", "bmi", "sex",
    "smoking", "exercise", "general_health",
    "physical_health_days", "mental_health_days",
    "year"
]

all_data = []

for year, (file, diabetes_col, sex_col) in FILES.items():

    print(f"\nProcessing {year}...")

    df = pd.read_sas(
        file,
        format="xport",
        encoding="infer"
    )

    required = [
        diabetes_col, sex_col, "_AGEG5YR", "_BMI5",
        "SMOKE100", "EXERANY2", "GENHLTH",
        "PHYSHLTH", "MENTHLTH"
    ]

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"{year}: Missing columns {missing}")

    part = pd.DataFrame({
        "diabetes": df[diabetes_col],
        "age_group": df["_AGEG5YR"],
        "bmi": df["_BMI5"],
        "sex": df[sex_col],
        "smoking": df["SMOKE100"],
        "exercise": df["EXERANY2"],
        "general_health": df["GENHLTH"],
        "physical_health_days": df["PHYSHLTH"],
        "mental_health_days": df["MENTHLTH"],
        "year": year
    })

    part["diabetes"] = pd.to_numeric(
        part["diabetes"], errors="coerce"
    )

    # Keep confirmed diabetes Yes and No
    part = part[part["diabetes"].isin([1, 3])].copy()

    part["diabetes"] = part["diabetes"].map({
        1: 1,
        3: 0
    })

    part["bmi"] = pd.to_numeric(
        part["bmi"], errors="coerce"
    ) / 100

    part.loc[
        ~part["bmi"].between(10, 80),
        "bmi"
    ] = pd.NA

    all_data.append(part)

    print("Valid records:", len(part))

    del df, part

combined = pd.concat(all_data, ignore_index=True)

# Save
os.makedirs("data/processed", exist_ok=True)
combined.to_csv(OUTPUT, index=False)

print("\n========== FINAL DATASET ==========")
print("Shape:", combined.shape)

print("\nRecords by year:")
print(combined.groupby("year").size())

print("\nDiabetes distribution:")
print(combined["diabetes"].value_counts())

print("\nMissing percentage:")
print((combined.isnull().mean() * 100).round(2))

print("\nSaved:", OUTPUT)