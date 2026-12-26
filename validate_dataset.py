import pandas as pd

file = "data/processed/brfss_2018_2021_final.csv"

df = pd.read_csv(file)

print("DATASET VALIDATION")
print("==================")

print("Shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

print("\nDiabetes distribution:")
print(df["diabetes"].value_counts())

print("\nDiabetes percentage:")
print(df["diabetes"].value_counts(normalize=True) * 100)

print("\nYear distribution:")
print(df["year"].value_counts().sort_index())

print("\nDuplicate feature combinations:")
print(df.duplicated().sum())

print("\nValidation completed.")