import pyreadstat

file = "data/raw/LLCP2021.XPT"

df, meta = pyreadstat.read_xport(file)

print("DIABETE4 metadata:")
print("Label:", meta.column_names_to_labels.get("DIABETE4"))

print("\nMissing ranges:")
print(meta.missing_ranges.get("DIABETE4", "None"))

print("\nMissing user values:")
print(meta.missing_user_values.get("DIABETE4", "None"))

print("\nDIABETE4 unique values:")
print(sorted(df["DIABETE4"].dropna().unique()))