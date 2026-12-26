import pandas as pd
import pyreadstat

file = "data/raw/LLCP2021.XPT"

print("========== PYREADSTAT ==========")

df1, meta = pyreadstat.read_xport(file)

print("Rows:", len(df1))
print(df1["DIABETE4"].value_counts(dropna=False).sort_index())

print("\nVariable label:")
print(meta.column_names_to_labels.get("DIABETE4"))

print("\n========== PANDAS ==========")

df2 = pd.read_sas(file, format="xport")

print("Rows:", len(df2))
print(df2["DIABETE4"].value_counts(dropna=False).sort_index())

print("\n========== COMPARISON ==========")
print("Same shape:", df1.shape == df2.shape)
print("Same values:",
      df1["DIABETE4"].equals(df2["DIABETE4"]))