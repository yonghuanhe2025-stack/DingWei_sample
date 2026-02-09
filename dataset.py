# dataset.py
import csv
import json
from dataclasses import asdict
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from utils_geo import LocalFrame, llh_to_local_m


def sniff_sep(path: str, encoding: str = "utf-8-sig", sample_chars: int = 65536) -> str:
    """
    Detect delimiter using csv.Sniffer on a sample.
    Works better than pandas sep=None in many Excel-export cases.
    """
    with open(path, "r", encoding=encoding, errors="ignore", newline="") as f:
        sample = f.read(sample_chars)

    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=[",", ";", "\t", "|"])
        return dialect.delimiter
    except Exception:
        return ","


def read_table_auto(path: str) -> pd.DataFrame:
    """
    Auto-read CSV/TSV-like files:
    - supports comma/semicolon/tab/pipe
    - supports UTF-8 BOM (utf-8-sig)
    - uses C-engine (fast) so low_memory is allowed
    """
    enc = "utf-8-sig"
    sep = sniff_sep(path, encoding=enc)
    df = pd.read_csv(path, sep=sep, encoding=enc, low_memory=False)

    # clean column names
    df.columns = [str(c).strip().lstrip("\ufeff") for c in df.columns]
    return df


def find_rssi_columns(df: pd.DataFrame) -> List[str]:
    # RSSI columns are like: rssi_4A_3F_DA_69_4C_2E
    return [c for c in df.columns if c.startswith("rssi_")]


class RSSILocDataset(Dataset):
    """
    One scene dataset:
    - station columns are fixed for this scene (auto from file unless provided)
    - missing RSSI usually encoded as -100 => treated as missing via mask
    - targets trained in local meters to stabilize training
    """

    def __init__(
        self,
        path: str,
        missing_rssi: float = -100.0,
        max_stations: int = 100,
        frame: LocalFrame = None,
        station_cols: List[str] = None,
        normalize_rssi: bool = True,
    ):
        self.path = path
        self.missing_rssi = float(missing_rssi)
        self.max_stations = int(max_stations)
        self.normalize_rssi = bool(normalize_rssi)

        df = read_table_auto(path)

        # required columns
        for k in ["lat", "lon", "alt"]:
            if k not in df.columns:
                raise ValueError(f"Missing required column: {k}. Current columns={list(df.columns)[:30]}...")

        # station cols
        if station_cols is None:
            station_cols = find_rssi_columns(df)
        station_cols = list(station_cols)

        if len(station_cols) == 0:
            raise ValueError("No rssi_* columns found in file.")
        if len(station_cols) > self.max_stations:
            raise ValueError(f"Stations={len(station_cols)} > max_stations={self.max_stations}")

        self.station_cols = station_cols
        self.N = len(station_cols)

        # local frame origin
        if frame is None:
            lat0 = float(pd.to_numeric(df["lat"], errors="coerce").mean())
            lon0 = float(pd.to_numeric(df["lon"], errors="coerce").mean())
            alt0 = float(pd.to_numeric(df["alt"], errors="coerce").mean())
            frame = LocalFrame(lat0=lat0, lon0=lon0, alt0=alt0)
        self.frame = frame

        # RSSI matrix
        rssi_mat = df[self.station_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)  # (M,N)
        # if NaN occurs, treat as missing
        rssi_mat = np.where(np.isfinite(rssi_mat), rssi_mat, self.missing_rssi).astype(np.float32)

        # mask: valid if > missing_rssi (e.g. -100 means missing)
        mask = (rssi_mat > self.missing_rssi).astype(np.float32)

        # normalize
        if self.normalize_rssi:
            # clip to a plausible range then map roughly to [-1, 1]
            rssi_clip = np.clip(rssi_mat, -95.0, -30.0)
            rssi_norm = (rssi_clip + 62.5) / 32.5  # -95 -> -1, -30 -> +1 approx
            rssi_norm = np.clip(rssi_norm, -1.0, 1.0).astype(np.float32)

            # for missing entries, value doesn't matter (mask=0), but keep stable:
            rssi_norm = np.where(mask > 0, rssi_norm, 0.0).astype(np.float32)
            rssi_use = rssi_norm
        else:
            rssi_use = np.where(mask > 0, rssi_mat, 0.0).astype(np.float32)

        # targets local meters
        lat_arr = pd.to_numeric(df["lat"], errors="coerce").to_numpy(dtype=np.float64)
        lon_arr = pd.to_numeric(df["lon"], errors="coerce").to_numpy(dtype=np.float64)
        alt_arr = pd.to_numeric(df["alt"], errors="coerce").to_numpy(dtype=np.float64)

        if not (np.isfinite(lat_arr).all() and np.isfinite(lon_arr).all() and np.isfinite(alt_arr).all()):
            raise ValueError("lat/lon/alt has NaN or invalid values after parsing.")

        targets_local = np.zeros((len(df), 3), dtype=np.float32)
        for i, (lat, lon, alt) in enumerate(zip(lat_arr, lon_arr, alt_arr)):
            x, y, z = llh_to_local_m(float(lat), float(lon), float(alt), self.frame)
            targets_local[i] = (x, y, z)

        self.rssi = rssi_use
        self.mask = mask
        self.target_local = targets_local
        self.station_ids = np.arange(self.N, dtype=np.int64)

    def __len__(self):
        return self.rssi.shape[0]

    def __getitem__(self, idx: int):
        return {
            "station_ids": torch.from_numpy(self.station_ids),     # (N,)
            "rssi": torch.from_numpy(self.rssi[idx]),              # (N,)
            "mask": torch.from_numpy(self.mask[idx]),              # (N,)
            "y": torch.from_numpy(self.target_local[idx]),         # (3,)
        }

    def export_meta(self) -> Dict:
        return {
            "path": self.path,
            "missing_rssi": float(self.missing_rssi),
            "max_stations": int(self.max_stations),
            "normalize_rssi": bool(self.normalize_rssi),
            "station_cols": self.station_cols,
            "frame": asdict(self.frame),
        }


def save_meta(meta: Dict, out_json: str):
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
