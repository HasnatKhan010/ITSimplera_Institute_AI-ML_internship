"""
Fetches the raw UCI Steel Industry Energy Consumption dataset if it isn't
already sitting in data/. Not required if Steel_industry_data.csv and
steel_industry_engineered.csv are already present (as they are in this repo).

Source: https://archive.ics.uci.edu/dataset/851/steel+industry+energy+consumption
"""
import os
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/851/steel+industry+energy+consumption.zip"


def main():
    target = os.path.join(HERE, "Steel_industry_data.csv")
    if os.path.exists(target):
        print(f"Already present: {target}")
        return
    print(f"Downloading dataset from {UCI_ZIP_URL} ...")
    import zipfile
    import io
    with urllib.request.urlopen(UCI_ZIP_URL) as resp:
        data = resp.read()
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        zf.extractall(HERE)
    print("Done. Raw CSV extracted to data/Steel_industry_data.csv")


if __name__ == "__main__":
    main()
