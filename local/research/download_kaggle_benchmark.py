"""Download Kaggle benchmark months using token from data/API_keys/kaggle_API.json."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KEY_PATH = ROOT / "data" / "API_keys" / "kaggle_API.json"
OUT_DIR = ROOT / "data" / "benchmark" / "kaggle"
DATASET = "mkechinov/ecommerce-behavior-data-from-multi-category-store"
MONTHS = ("2019-Oct.csv", "2019-Nov.csv", "2019-Dec.csv")


def _load_token() -> str:
    if not KEY_PATH.exists():
        raise FileNotFoundError(f"Kaggle API file not found: {KEY_PATH}")
    data = json.loads(KEY_PATH.read_text(encoding="utf-8"))
    token = data.get("API_key") or data.get("key") or data.get("token")
    if not token:
        raise ValueError(f"No API_key in {KEY_PATH}")
    return str(token).strip()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["KAGGLE_API_TOKEN"] = _load_token()

    for filename in MONTHS:
        dest = OUT_DIR / filename
        if dest.exists() and dest.stat().st_size > 0:
            print(f"Already present: {filename}")
            continue
        print(f"Downloading {filename} ...")
        try:
            subprocess.run(
                [
                    sys.executable, "-m", "kaggle", "datasets", "download",
                    "-d", DATASET, "-f", filename,
                    "-p", str(OUT_DIR), "-o",
                ],
                check=True,
                env=env,
                cwd=str(OUT_DIR),
            )
        except subprocess.CalledProcessError as exc:
            print(f"  FAILED: {filename} ({exc})")
            continue
        zip_path = OUT_DIR / f"{filename}.zip"
        if not dest.exists() and zip_path.exists():
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(OUT_DIR)
            zip_path.unlink(missing_ok=True)
        if not dest.exists():
            raise FileNotFoundError(
                f"Expected {dest} after download; contents: {[p.name for p in OUT_DIR.iterdir()]}"
            )
        print(f"  OK ({dest.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
