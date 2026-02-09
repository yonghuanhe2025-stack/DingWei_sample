# eval_dataset.py
import json
import argparse
import numpy as np
import pandas as pd
import torch

from model import DeepSetsRSSILoc
from utils_geo import LocalFrame, llh_to_local_m, local_m_to_llh


def normalize_rssi_value(rssi: float) -> float:
    rssi_clip = np.clip(rssi, -95.0, -30.0)
    rssi_norm = (rssi_clip + 62.5) / 32.5
    return float(np.clip(rssi_norm, -1.0, 1.0))


def load_bundle(ckpt_path: str, meta_path: str, device: str = None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    station_cols = meta["station_cols"]
    N = len(station_cols)

    frame = LocalFrame(**meta["frame"])
    missing_rssi = float(meta["missing_rssi"])
    normalize_rssi = bool(meta["normalize_rssi"])

    model = DeepSetsRSSILoc(num_stations=N, emb_dim=16, point_dim=64, hidden_dim=128, dropout=0.0).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    col_to_idx = {c: i for i, c in enumerate(station_cols)}
    return model, station_cols, col_to_idx, frame, missing_rssi, normalize_rssi, device


@torch.no_grad()
def infer_row(model, device, station_cols, col_to_idx, frame, missing_rssi, normalize_rssi, row):
    """
    row: pandas Series of one sample (must contain rssi_* + lat/lon/alt)
    returns dict with prediction and errors
    """
    N = len(station_cols)

    # Build aligned RSSI vector from this row
    rssi_vec = np.full((N,), missing_rssi, dtype=np.float32)
    for c in station_cols:
        if c in row.index:
            v = row[c]
            try:
                v = float(v)
            except Exception:
                v = missing_rssi
            rssi_vec[col_to_idx[c]] = v

    # valid mask: treat <= missing_rssi as missing
    mask = (rssi_vec > missing_rssi).astype(np.float32)

    # normalize
    if normalize_rssi:
        for i in range(N):
            if mask[i] > 0:
                rssi_vec[i] = normalize_rssi_value(rssi_vec[i])
            else:
                rssi_vec[i] = 0.0
    else:
        rssi_vec = np.where(mask > 0, rssi_vec, 0.0).astype(np.float32)

    # forward
    station_ids = torch.arange(N, dtype=torch.long)[None, :].to(device)
    rssi_t = torch.from_numpy(rssi_vec)[None, :].to(device)
    mask_t = torch.from_numpy(mask)[None, :].to(device)

    pred_local = model(station_ids, rssi_t, mask_t).cpu().numpy().reshape(-1)  # (3,)

    # pred llh
    pred_lat, pred_lon, pred_alt = local_m_to_llh(pred_local[0], pred_local[1], pred_local[2], frame)

    # gt llh -> gt local
    gt_lat = float(row["lat"])
    gt_lon = float(row["lon"])
    gt_alt = float(row["alt"])
    gt_local = np.array(llh_to_local_m(gt_lat, gt_lon, gt_alt, frame), dtype=np.float32)

    # errors in local frame (meters)
    err = pred_local - gt_local
    err_e, err_n, err_u = float(err[0]), float(err[1]), float(err[2])
    err_2d = float(np.sqrt(err_e**2 + err_n**2))
    err_3d = float(np.sqrt(err_e**2 + err_n**2 + err_u**2))

    return {
        "pred_lat": float(pred_lat),
        "pred_lon": float(pred_lon),
        "pred_alt": float(pred_alt),
        "gt_lat": gt_lat,
        "gt_lon": gt_lon,
        "gt_alt": gt_alt,
        "err_e_m": err_e,
        "err_n_m": err_n,
        "err_u_m": err_u,
        "err_2d_m": err_2d,
        "err_3d_m": err_3d,
        "num_valid_stations": int(mask.sum()),
    }


def sniff_sep(path: str, encoding: str = "utf-8-sig", sample_chars: int = 65536) -> str:
    import csv
    with open(path, "r", encoding=encoding, errors="ignore", newline="") as f:
        sample = f.read(sample_chars)
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=[",", ";", "\t", "|"])
        return dialect.delimiter
    except Exception:
        return ","


def read_csv_auto(path: str) -> pd.DataFrame:
    enc = "utf-8-sig"
    sep = sniff_sep(path, encoding=enc)
    df = pd.read_csv(path, sep=sep, encoding=enc, low_memory=False)
    df.columns = [str(c).strip().lstrip("\ufeff") for c in df.columns]
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="checkpoints/W002/best.pt")
    ap.add_argument("--meta", required=True, help="checkpoints/W002/meta.json")
    ap.add_argument("--data", required=True, help="CSV of the same scene (train/val/all)")
    ap.add_argument("--out", default="eval_out.csv", help="output csv path")
    ap.add_argument("--limit", type=int, default=0, help="0 means no limit")
    args = ap.parse_args()

    model, station_cols, col_to_idx, frame, missing_rssi, normalize_rssi, device = load_bundle(args.ckpt, args.meta)

    df = read_csv_auto(args.data)

    # basic checks
    for k in ["lat", "lon", "alt"]:
        if k not in df.columns:
            raise ValueError(f"Missing column {k} in data file.")
    miss_cols = [c for c in station_cols if c not in df.columns]
    if len(miss_cols) > 0:
        raise ValueError(
            f"Data file is missing {len(miss_cols)} station columns from meta.json.\n"
            f"Example missing: {miss_cols[:5]}"
        )

    # evaluate rows
    rows = []
    n = len(df) if args.limit <= 0 else min(len(df), args.limit)

    # keep some original fields if exist
    keep_fields = [c for c in ["data_id", "start_timestamp", "end_timestamp"] if c in df.columns]

    for i in range(n):
        row = df.iloc[i]
        out = infer_row(model, device, station_cols, col_to_idx, frame, missing_rssi, normalize_rssi, row)

        # attach index + optional metadata
        out["row_idx"] = i
        for k in keep_fields:
            out[k] = row[k]
        rows.append(out)

    out_df = pd.DataFrame(rows)

    # summary print
    print("==== EVAL SUMMARY (meters) ====")
    print(f"rows: {len(out_df)}")
    print(f"mean err_2d: {out_df['err_2d_m'].mean():.3f}")
    print(f"median err_2d: {out_df['err_2d_m'].median():.3f}")
    print(f"p95 err_2d: {out_df['err_2d_m'].quantile(0.95):.3f}")
    print(f"mean err_3d: {out_df['err_3d_m'].mean():.3f}")
    print(f"p95 err_3d: {out_df['err_3d_m'].quantile(0.95):.3f}")

    out_df.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"saved: {args.out}")


if __name__ == "__main__":
    main()
