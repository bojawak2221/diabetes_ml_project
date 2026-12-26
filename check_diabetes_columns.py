import pandas as pd

files = {
    2018: "data/raw/LLCP2018.XPT",
    2019: "data/raw/LLCP2019.XPT",
    2020: "data/raw/LLCP2020.XPT",
    2021: "data/raw/LLCP2021.XPT"
}

for year, file in files.items():
    print("\n==========", year, "==========")

    df = pd.read_sas(file, format="xport", encoding="infer")

    matches = [
        col for col in df.columns
        if "DIABET" in col.upper()
    ]

    print("Diabetes columns:", matches)

    for col in matches:
        print("\n", col)
        print(df[col].value_counts(dropna=False).head(10))

    del df