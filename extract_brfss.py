import zipfile
import glob
import os

for f in glob.glob("data/raw/LLCP20*XPT.zip"):
    print("\nChecking:", os.path.basename(f))

    try:
        with zipfile.ZipFile(f, "r") as z:
            for name in z.namelist():
                clean_name = name.strip()
                print("Extracting:", repr(name))

                if clean_name.lower().endswith(".xpt"):
                    data = z.read(name)
                    output = os.path.join("data/raw", os.path.basename(clean_name))

                    with open(output, "wb") as out:
                        out.write(data)

                    print("Saved:", output, "Size:", len(data))

    except zipfile.BadZipFile:
        print("ERROR: This file is not a valid ZIP:", f)
