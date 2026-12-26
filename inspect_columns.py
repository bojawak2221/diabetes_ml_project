import pandas as pd

files = {
    2018: "data/raw/LLCP2018.XPT",
    2019: "data/raw/LLCP2019.XPT",
    2020: "data/raw/LLCP2020.XPT",
    2021: "data/raw/LLCP2021.XPT"
}

keywords = [
    "DIABETE", "AGEG5YR", "BMI5", "SEXVAR",
    "BPHIGH", "CHOLCHK", "SMOKE100", "EXERANY2",
    "GENHLTH", "PHYSHLTH", "MENTHLTH",
    "LLCPWT", "STSTR", "PSU"
]

for year, file in files.items():

    print("\n" + "=" * 60)
    print(f"BRFSS {year}")

    df = pd.read_sas(file, format="xport", encoding="infer")

    print("Records:", len(df))

    for keyword in keywords:
        matches = [c for c in df.columns if keyword in c.upper()]
        print(f"{keyword}: {matches}")

    del df

print("\nCompleted.")