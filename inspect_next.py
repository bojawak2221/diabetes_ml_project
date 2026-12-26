import pyreadstat

path = r"data\raw\LLCP2021.XPT"

df, meta = pyreadstat.read_xport(path, metadataonly=True)

print("BMI RELATED VARIABLES:")
for c in meta.column_names:
    if "BMI" in c:
        print(c)

columns = [
    "DIABETE4", "_AGEG5YR", "SEXVAR",
    "_RFHYPE6", "_CHOLCH3", "SMOKE100",
    "EXERANY2", "GENHLTH", "PHYSHLTH",
    "MENTHLTH"
]

data, metadata = pyreadstat.read_xport(path, usecols=columns)

print("\nTOTAL RECORDS:", len(data))

print("\nDIABETES DISTRIBUTION:")
print(data["DIABETE4"].value_counts(dropna=False).sort_index())

print("\nMISSING VALUES:")
print(data.isna().sum())

print("\nFIRST FIVE ROWS:")
print(data.head())
