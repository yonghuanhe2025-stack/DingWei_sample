# infer.py
import json
import argparse
import numpy as np
import torch

from model import DeepSetsRSSILoc
from utils_geo import LocalFrame, local_m_to_llh


def normalize_rssi_value(rssi: float) -> float:
    rssi_clip = np.clip(rssi, -95.0, -30.0)
    rssi_norm = (rssi_clip + 62.5) / 32.5
    return float(np.clip(rssi_norm, -1.0, 1.0))


def load_model(ckpt_path: str, meta_path: str, device: str = None):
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
    return model, station_cols, frame, missing_rssi, normalize_rssi, device


@torch.no_grad()
def infer_one(model, station_cols, frame, missing_rssi, normalize_rssi, device, rssi_dict):
    """
    rssi_dict supports keys:
      - "4A_3F_..." (raw MAC-like)
      - "rssi_4A_3F_..." (full column name)
    """
    N = len(station_cols)
    rssi_vec = np.full((N,), missing_rssi, dtype=np.float32)

    # fast lookup map
    col_to_idx = {c: i for i, c in enumerate(station_cols)}

    for k, v in rssi_dict.items():
        col = k if k.startswith("rssi_") else ("rssi_" + k)
        if col in col_to_idx:
            rssi_vec[col_to_idx[col]] = float(v)

    mask = (rssi_vec > missing_rssi).astype(np.float32)

    if normalize_rssi:
        for i in range(N):
            if mask[i] > 0:
                rssi_vec[i] = normalize_rssi_value(rssi_vec[i])
            else:
                rssi_vec[i] = 0.0
    else:
        rssi_vec = np.where(mask > 0, rssi_vec, 0.0).astype(np.float32)

    station_ids = torch.arange(N, dtype=torch.long)[None, :].to(device)  # (1,N)
    rssi = torch.from_numpy(rssi_vec)[None, :].to(device)                # (1,N)
    mask_t = torch.from_numpy(mask)[None, :].to(device)                  # (1,N)

    pred_local = model(station_ids, rssi, mask_t).cpu().numpy().reshape(-1)
    lat, lon, alt = local_m_to_llh(pred_local[0], pred_local[1], pred_local[2], frame)

    return {
        "pred_local_m": pred_local.tolist(),
        "pred_llh": {"lat": float(lat), "lon": float(lon), "alt": float(alt)},
        "num_valid_stations": int(mask.sum()),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--rssi_json", required=True, help='JSON string or path: {"4A_..":-72,...}')
    args = ap.parse_args()

    try:
        rssi_dict = json.loads(args.rssi_json)
    except json.JSONDecodeError:
        with open(args.rssi_json, "r", encoding="utf-8") as f:
            rssi_dict = json.load(f)

    model, station_cols, frame, missing_rssi, normalize_rssi, device = load_model(args.ckpt, args.meta)
    out = infer_one(model, station_cols, frame, missing_rssi, normalize_rssi, device, rssi_dict)
    print(json.dumps(out, ensure_ascii=False, indent=2))
