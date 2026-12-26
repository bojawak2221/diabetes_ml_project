
from pathlib import Path
import numpy as np
import pandas as pd

# ==========================================
# ETHIOPIAN SYNTHETIC DIABETES DATASET
# 720,000 SYNTHETIC RECORDS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = DATA_DIR / "ethiopian_diabetes.csv"

N = 720_000
rng = np.random.default_rng(42)

print("=" * 60)
print("ETHIOPIAN SYNTHETIC DIABETES DATA GENERATOR")
print("=" * 60)

# Simplified region categories for synthetic simulation
regions = [
    "Addis Ababa",
    "Afar",
    "Amhara",
    "Benishangul-Gumuz",
    "Central Ethiopia",
    "Dire Dawa",
    "Gambela",
    "Harari",
    "Oromia",
    "Sidama",
    "Somali",
    "South Ethiopia",
    "South West Ethiopia",
    "Tigray"
]

# Generate demographic variables
data = pd.DataFrame({
    "ID": np.arange(1, N + 1),

    "Age": rng.integers(18, 85, N),

    "Gender": rng.choice(
        ["Male", "Female"],
        N,
        p=[0.49, 0.51]
    ),

    "Region": rng.choice(regions, N),

    "Year_EC": rng.choice(
        [2015, 2016, 2017, 2018],
        N
    ),

    "Pregnancies": rng.poisson(2, N),

    "Glucose": np.clip(
        rng.normal(110, 25, N), 55, 250
    ).round(1),

    "BloodPressure": np.clip(
        rng.normal(75, 12, N), 40, 140
    ).round(1),

    "SkinThickness": np.clip(
        rng.normal(25, 8, N), 5, 60
    ).round(1),

    "Insulin": np.clip(
        rng.normal(100, 45, N), 10, 400
    ).round(1),

    "BMI": np.clip(
        rng.normal(25, 5, N), 14, 50
    ).round(1),

    "DiabetesPedigreeFunction": np.clip(
        rng.gamma(2, 0.25, N), 0.05, 2.5
    ).round(3)
})

# Create an artificial probability for synthetic labels.
# This is NOT a validated medical risk equation.
score = (
    -3.0
    + 0.025 * (data["Glucose"] - 100)
    + 0.035 * (data["Age"] - 40)
    + 0.045 * (data["BMI"] - 25)
    + 0.35 * data["DiabetesPedigreeFunction"]
    + 0.08 * data["Pregnancies"]
)

probability = 1 / (1 + np.exp(-score))

# Random synthetic outcome
data["Outcome"] = (
    rng.random(N) < probability
).astype(int)

# Save dataset
data.to_csv(OUTPUT_FILE, index=False)

print("\nDataset generated successfully!")
print("Total records:", len(data))
print("Total columns:", len(data.columns))
print("Output file:", OUTPUT_FILE)

print("\nRegion distribution:")
print(data["Region"].value_counts())

print("\nYear distribution:")
print(data["Year_EC"].value_counts().sort_index())

print("\nSynthetic Outcome distribution:")
print(data["Outcome"].value_counts())

print("\nDataset preview:")
print(data.head())

print("\nDataset shape:", data.shape)
print("=" * 60)
