"""Download IBM HR Analytics Employee Attrition dataset into data/raw/."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import (  # noqa: E402
    DATASET_MIRRORS,
    DATASET_SOURCE,
    RAW_CSV_NAME,
    ensure_dirs,
    raw_csv_path,
    save_json,
    METRICS_DIR,
)


def download_dataset(force: bool = False) -> Path:
    ensure_dirs()
    out = raw_csv_path()
    if out.exists() and not force:
        print(f"Dataset already present: {out}")
        return out

    last_error = None
    for url in DATASET_MIRRORS:
        try:
            print(f"Downloading from: {url}")
            resp = requests.get(url, timeout=60)
            resp.raise_for_status()
            # Validate as CSV
            out.write_bytes(resp.content)
            df = pd.read_csv(out)
            if "Attrition" not in df.columns:
                # Some mirrors use different casing / names
                raise ValueError(f"Missing Attrition column. Columns={list(df.columns)}")
            # Normalize filename content if needed
            if out.name != RAW_CSV_NAME:
                pass
            print(f"Saved {len(df)} rows x {df.shape[1]} cols -> {out}")
            meta = {
                "kaggle_source": DATASET_SOURCE,
                "download_url_used": url,
                "n_rows": int(len(df)),
                "n_cols": int(df.shape[1]),
                "columns": list(df.columns),
                "disclaimer": (
                    "IBM HR Analytics Employee Attrition is synthetic/fictional HR data "
                    "and should not be described as a representative sample of actual employees."
                ),
            }
            save_json(meta, METRICS_DIR / "dataset_meta.json")
            return out
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            print(f"Failed: {exc}")
            if out.exists():
                out.unlink()

    raise RuntimeError(f"Could not download dataset. Last error: {last_error}")


if __name__ == "__main__":
    download_dataset()
