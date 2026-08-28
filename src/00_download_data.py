"""Download Building Data Genome Project 2 (BDG2) files needed for the study.

The CSVs are Git-LFS tracked in the GitHub repo, so the real content is fetched
via media.githubusercontent.com (raw.githubusercontent returns LFS pointers).
Saves to ../data/raw/.

Run:  py -3 src/00_download_data.py
"""
import os
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.abspath(os.path.join(HERE, "..", "data", "raw"))
os.makedirs(RAW_DIR, exist_ok=True)

BASE = ("https://media.githubusercontent.com/media/buds-lab/"
        "building-data-genome-project-2/master/data")

# name -> (url, expected_size_bytes)
FILES = {
    "metadata.csv": (f"{BASE}/metadata/metadata.csv", 272024),
    "weather.csv": (f"{BASE}/weather/weather.csv", 19457782),
    "electricity_cleaned.csv": (f"{BASE}/meters/cleaned/electricity_cleaned.csv", 174977911),
}

UA = {"User-Agent": "Mozilla/5.0 (BDG2 research data fetch)"}


def download(url, dest, expected=None):
    tmp = dest + ".part"
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=120) as r:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        last = time.time()
        with open(tmp, "wb") as f:
            while True:
                chunk = r.read(1 << 18)  # 256 KB
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if time.time() - last > 5:
                    pct = (100 * done / total) if total else 0
                    print(f"  {os.path.basename(dest)}: {done/1e6:.1f} MB ({pct:.0f}%)", flush=True)
                    last = time.time()
    os.replace(tmp, dest)
    size = os.path.getsize(dest)
    if expected and abs(size - expected) > 1024:
        print(f"  WARNING {os.path.basename(dest)}: got {size}, expected {expected}", flush=True)
    return size


def main():
    for name, (url, expected) in FILES.items():
        dest = os.path.join(RAW_DIR, name)
        if os.path.exists(dest) and abs(os.path.getsize(dest) - expected) <= 1024:
            print(f"SKIP {name} (already {os.path.getsize(dest)} bytes)", flush=True)
            continue
        print(f"DOWNLOAD {name} ...", flush=True)
        size = download(url, dest, expected)
        print(f"DONE {name}: {size} bytes", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
