"""Public dataset acquisition and strict input checks."""
from pathlib import Path
import hashlib
import json
import urllib.request
import zipfile

import numpy as np
import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
SOURCE = "https://doi.org/10.24432/C5W894"


def download(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    archive = directory / "bike-sharing.zip"
    if not archive.exists():
        with urllib.request.urlopen(URL, timeout=60) as response:
            archive.write_bytes(response.read())
    with zipfile.ZipFile(archive) as bundle:
        # Extract only the expected member; never unpack arbitrary archive paths.
        matches = [n for n in bundle.namelist() if Path(n).name == "hour.csv"]
        if len(matches) != 1:
            raise ValueError("Expected exactly one hour.csv in the public archive")
        csv_path = directory / "hour.csv"
        csv_path.write_bytes(bundle.read(matches[0]))
    provenance = {"source": SOURCE, "download_url": URL, "license": "CC BY 4.0",
                  "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
                  "csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest()}
    (directory / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return csv_path


def load_hourly(path: Path) -> tuple[pd.DataFrame, dict]:
    raw = pd.read_csv(path)
    required = {"dteday", "hr", "holiday", "workingday", "cnt"}
    if required - set(raw):
        raise ValueError(f"Missing columns: {sorted(required - set(raw))}")
    if raw[list(required)].isna().any().any():
        raise ValueError("Required input columns contain missing values")
    hours = pd.to_numeric(raw.hr, errors="raise")
    counts = pd.to_numeric(raw.cnt, errors="raise")
    if not np.isfinite(hours).all() or not hours.between(0, 23).all() or not (hours % 1 == 0).all():
        raise ValueError("Hour must be an integer from 0 through 23")
    if not np.isfinite(counts).all() or (counts < 0).any() or not (counts % 1 == 0).all():
        raise ValueError("Demand must contain finite nonnegative integers")
    for flag in ["holiday", "workingday"]:
        if not raw[flag].isin([0, 1]).all():
            raise ValueError(f"{flag} must be binary")
    raw["timestamp"] = pd.to_datetime(raw.dteday, errors="raise") + pd.to_timedelta(hours, unit="h")
    if raw.timestamp.duplicated().any():
        raise ValueError("Duplicate hourly timestamps")
    raw["cnt"] = counts
    frame = raw.set_index("timestamp").sort_index()
    quality = {"observed_rows": len(frame), "start": str(frame.index.min()),
               "end": str(frame.index.max()), "missing_clock_hours":
               len(pd.date_range(frame.index.min(), frame.index.max(), freq="h")) - len(frame),
               "csv_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return frame, quality
