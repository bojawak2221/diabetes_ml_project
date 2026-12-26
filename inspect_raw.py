
import pandas as pd

df = pd.read_sas(
    "data/raw/LLCP2021.XPT",
    format="xport"
)

print("RAW SHAPE:", df.shape)
print("\nDIABETES UNIQUE VALUES:")
print(df["DIABETE4"].unique())

print("\nDIABETES VALUE COUNTS:")
print(df["DIABETE4"].value_counts(dropna=False))

print("\nBMI DATA:")
print(df["_BMI5"].describe())

print("\nAGE DATA:")
print(df["_AGEG5YR"].value_counts(dropna=False))
