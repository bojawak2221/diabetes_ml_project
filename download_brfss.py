
import requests
import os

os.makedirs("data/raw", exist_ok=True)

files = {
    2018: "https://www.cdc.gov/brfss/annual_data/2018/files/LLCP2018XPT.zip",
    2019: "https://www.cdc.gov/brfss/annual_data/2019/files/LLCP2019XPT.zip",
    2020: "https://www.cdc.gov/brfss/annual_data/2020/files/LLCP2020XPT.zip",
}

for year, url in files.items():
    output = f"data/raw/LLCP{year}XPT.zip"
    print(f"\nDownloading BRFSS {year}...")

    try:
        response = requests.get(url, stream=True, timeout=120)
        response.raise_for_status()

        with open(output, "wb") as f:
            for chunk in response.iter_content(1024 * 1024):
                if chunk:
                    f.write(chunk)

        print(f"Downloaded: {output}")

    except Exception as e:
        print(f"Download failed for {year}: {e}")

print("\nDownload process finished.")
