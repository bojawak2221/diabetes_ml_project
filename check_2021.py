import pandas as pd
import pyreadstat

file = "data/raw/LLCP2021.XPT"

df, meta = pyreadstat.read_xport(file)

print("Rows:", len(df))
print("DIABETE4 dtype:", df["DIABETE4"].dtype)

print("\nDIABETE4 values:")
print(df["DIABETE4"].value_counts(dropna=False).sort_index())

print("\nDIABETE4 value labels:")
print(meta.variable_value_labels.get("DIABETE4", "No labels found"))

print("\nFirst 20 values:")
print(df["DIABETE4"].head(20).to_list())