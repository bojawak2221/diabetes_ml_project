import pandas as pd
import os

files = [
    "data/raw/LLCP2018.XPT",
    "data/raw/LLCP2019.XPT",
    "data/raw/LLCP2020.XPT",
    "data/raw/LLCP2021.XPT"
]

for file in files:
    print("\n" + "=" * 60)
    print("FILE:", file)

    df = pd.read_sas(file, format="xport", encoding="utf-8")

    print("Shape:", df.shape)

    columns = [
        "DIABETE4",
        "_AGEG5YR",
        "_BMI5",
        "SEXVAR",
        "BPHIGH6",
        "CHOLCHK3",
        "SMOKE100",
        "EXERANY2",
        "GENHLTH"
    ]

    for col in columns:
        if col in df.columns:
            print(col, "FOUND")
        else:
            print(col, "NOT FOUND")

    del df

print("\nInspection completed.")