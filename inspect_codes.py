import pyreadstat

path = r"data\raw\LLCP2021.XPT"

cols = [
    "DIABETE4", "_AGEG5YR", "SEXVAR",
    "_RFHYPE6", "_CHOLCH3", "SMOKE100",
    "EXERANY2", "GENHLTH", "PHYSHLTH",
    "MENTHLTH"
]

df, meta = pyreadstat.read_xport(path, usecols=cols)

print("TOTAL RECORDS:", len(df))

for col in cols:
    print("\n", col)
    print(df[col].value_counts(dropna=False).sort_index())

print("\nBMI VARIABLES:")
all_cols, metadata = pyreadstat.read_xport(path, metadataonly=True)
for c in metadata.column_names:
    if "BMI" in c:
        print(c)
