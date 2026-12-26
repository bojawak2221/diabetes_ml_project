import pandas as pd

input_file = "data/processed/brfss_2018_2021_clean.csv"
output_file = "data/processed/brfss_2018_2021_final.csv"

df = pd.read_csv(input_file)

print("Original shape:", df.shape)

# Convert invalid response codes to missing values
for col in ["sex", "smoking", "exercise", "general_health"]:
    df[col] = df[col].replace([7, 9], pd.NA)

# Convert health-day response codes
for col in ["physical_health_days", "mental_health_days"]:
    df[col] = df[col].replace({88: 0, 77: pd.NA, 99: pd.NA})

# Validate BMI
df.loc[~df["bmi"].between(10, 80), "bmi"] = pd.NA

# Do not remove repeated feature combinations automatically
# Age code 14 is retained until verified against the official codebook.

df.to_csv(output_file, index=False)

print("\nCLEANING COMPLETED")
print("Final shape:", df.shape)
print("Missing values:")
print(df.isna().sum())
print("\nSaved to:", output_file)