"""
Downloads the Steel Industry Energy Consumption Dataset from UCI and saves it
as data/Steel_industry_data.csv.

Usage:
    python data/download_data.py

Two methods are tried, in order:
1. The official `ucimlrepo` package (recommended by UCI's own dataset page).
2. A direct download + unzip of the static UCI archive, as a fallback if
   `ucimlrepo` isn't installed or the API endpoint is unreachable.
"""
import sys
import zipfile
import io
from pathlib import Path

OUT_PATH = Path(__file__).parent / "Steel_industry_data.csv"
ZIP_URL = "https://archive.ics.uci.edu/static/public/851/steel+industry+energy+consumption.zip"


def try_ucimlrepo():
    from ucimlrepo import fetch_ucirepo
    import pandas as pd

    dataset = fetch_ucirepo(id=851)
    X = dataset.data.features
    y = dataset.data.targets
    df = pd.concat([X, y], axis=1) if y is not None else X
    df.to_csv(OUT_PATH, index=False)
    return True


def try_direct_zip():
    import requests

    response = requests.get(ZIP_URL, timeout=30)
    response.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
        csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not csv_names:
            raise FileNotFoundError("No CSV found inside the downloaded zip.")
        with zf.open(csv_names[0]) as f:
            OUT_PATH.write_bytes(f.read())
    return True


def main():
    if OUT_PATH.exists():
        print(f"{OUT_PATH} already exists — skipping download.")
        return

    for method_name, method in [("ucimlrepo", try_ucimlrepo), ("direct zip download", try_direct_zip)]:
        try:
            print(f"Trying method: {method_name} ...")
            method()
            print(f"Success. Dataset saved to {OUT_PATH}")
            return
        except Exception as e:
            print(f"  {method_name} failed: {e}")

    print(
        "\nBoth automated methods failed. Please download the dataset manually from:\n"
        f"  {ZIP_URL}\n"
        f"and place Steel_industry_data.csv at:\n  {OUT_PATH}"
    )
    sys.exit(1)


if __name__ == "__main__":
    main()
