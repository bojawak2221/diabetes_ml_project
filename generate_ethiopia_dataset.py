
import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(42)

TOTAL = 750_000
YEARS = [2023, 2024, 2025]
PER_YEAR = TOTAL // 3

regions = [
    "Afar",
    "Amhara",
    "Benishangul-Gumuz",
    "Central Ethiopia",
    "Gambela",
    "Harari",
    "Oromia",
    "Sidama",
    "Somali",
    "South Ethiopia",
    "Southwest Ethiopia",
    "Tigray",
    "Addis Ababa",
    "Dire Dawa"
]

region_prob = np.array([
    0.04, 0.15, 0.03, 0.06,
    0.02, 0.01, 0.22, 0.05,
    0.08, 0.07, 0.05, 0.07,
    0.12, 0.03
])

# Normalize probabilities
region_prob = region_prob / region_prob.sum()

all_data = []

for year in YEARS:
    n = PER_YEAR

    age = np.random.randint(18, 86, n)

    sex = np.random.choice(
        ["Male", "Female"], n, p=[0.49, 0.51]
    )

    region = np.random.choice(
        regions, n, p=region_prob
    )

    residence = np.random.choice(
        ["Urban", "Rural"], n, p=[0.35, 0.65]
    )

    bmi = np.clip(
        np.random.normal(24.5, 4.8, n), 15, 50
    ).round(1)

    smoking = np.random.choice(
        ["Yes", "No"], n, p=[0.12, 0.88]
    )

    physical_activity = np.random.choice(
        ["Low", "Moderate", "High"],
        n,
        p=[0.30, 0.45, 0.25]
    )

    systolic_bp = np.clip(
        105 + age * 0.35 + bmi * 0.35
        + np.random.normal(0, 12, n),
        85, 210
    ).round(0)

    diastolic_bp = np.clip(
        65 + bmi * 0.25
        + np.random.normal(0, 9, n),
        45, 125
    ).round(0)

    blood_glucose = np.clip(
        88 + (age - 18) * 0.25
        + (bmi - 24) * 0.8
        + np.random.normal(0, 18, n),
        55, 250
    ).round(1)

    family_history = np.random.choice(
        ["Yes", "No"], n, p=[0.20, 0.80]
    )

    risk_score = (
        -3.0
        + 0.035 * (age - 40)
        + 0.045 * (bmi - 25)
        + 0.035 * (blood_glucose - 100)
        + 0.55 * (family_history == "Yes")
    )

    probability = 1 / (1 + np.exp(-risk_score))
    diabetes = np.random.binomial(1, probability)

    year_data = pd.DataFrame({
        "year": year,
        "age": age,
        "sex": sex,
        "region": region,
        "residence": residence,
        "bmi": bmi,
        "smoking": smoking,
        "physical_activity": physical_activity,
        "systolic_bp": systolic_bp,
        "diastolic_bp": diastolic_bp,
        "blood_glucose": blood_glucose,
        "family_history": family_history,
        "diabetes": diabetes,
        "data_type": "Synthetic"
    })

    all_data.append(year_data)

    print(f"Generated {year}: {len(year_data):,}")

df = pd.concat(all_data, ignore_index=True)

# Ensure every region is represented.
assert set(regions).issubset(set(df["region"].unique()))

output = Path(
    "data/processed/"
    "ethiopia_diabetes_synthetic_2023_2025_750k.csv"
)

output.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(output, index=False)

print("\nDATASET GENERATION COMPLETED")
print("Total records:", len(df))
print("Number of regions:", df["region"].nunique())

print("\nRegion distribution:")
print(df["region"].value_counts().sort_index())

print("\nYear distribution:")
print(df["year"].value_counts().sort_index())

print("\nDiabetes distribution:")
print(df["diabetes"].value_counts())

print("\nSaved:", output)
