import pandas as pd

file = "data/processed/ethiopia_diabetes_synthetic_2023_2025_750k.csv"

df = pd.read_csv(file)

analysis = df.groupby("region").agg(
    total_records=("diabetes", "count"),
    diabetes_cases=("diabetes", "sum"),
    years=("year", "nunique")
)

analysis["no_diabetes"] = (
    analysis["total_records"] - analysis["diabetes_cases"]
)

analysis["diabetes_percentage"] = (
    analysis["diabetes_cases"] /
    analysis["total_records"] * 100
).round(2)

analysis = analysis.sort_values(
    "diabetes_percentage", ascending=False
)

print("\nREGION-WISE DIABETES ANALYSIS")
print(analysis)

analysis.to_csv(
    "reports/region_wise_diabetes_analysis.csv"
)

print("\nAnalysis saved successfully.")