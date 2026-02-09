# RSSI Localization (Single-Scene) — PyTorch DeepSets

This project trains a PyTorch model to regress **latitude/longitude/altitude** from a **variable number of fixed stations' RSSI** values (up to 100).
Each training run targets **one scene** (i.e., one fixed station set / deployment).

## Key ideas
- Input is a **set** of stations: (station_id embedding + RSSI value), aggregated by **masked mean pooling** (DeepSets).
- Missing RSSI (e.g., -100) is treated as **missing**, excluded via mask.
- Targets are trained in a **local tangent plane** in meters: (x_east, y_north, z_up), then converted back to lat/lon/alt.

## Requirements
- Python >= 3.9
- PyTorch, pandas, numpy, tqdm

Install:
```bash
pip install -r requirements.txt
```

## Data format (CSV)
Your CSV must contain:
- `lat`, `lon`, `alt`
- RSSI columns: `rssi_...` (any number, up to 100). Example: `rssi_4A_3F_DA_69_4C_2E`

Other columns (e.g., timestamps) are ignored.

## Train (one scene)
```bash
python train.py --data data/scene_W002.csv --out checkpoints/W002 --epochs 300 --batch 64
```

Outputs:
- `checkpoints/W002/best.pt`
- `checkpoints/W002/meta.json` (station columns mapping + local frame origin + normalization config)

## Inference
Create a JSON file with observed RSSI values (keys can be `MAC` or full `rssi_MAC`):
```json
{
  "4A_3F_DA_69_4C_2E": -72,
  "6A_C6_3A_FC_05_3A": -62,
  "E2_98_06_1C_C0_5B": -81
}
```

Run:
```bash
python infer.py --ckpt checkpoints/W002/best.pt --meta checkpoints/W002/meta.json --rssi_json rssi_one.json
```

## Notes
- This repo is **single-scene** by design. If your station set changes, retrain a new model & meta for that scene.
- If you want multi-scene / transfer learning, we can extend to a scene embedding or meta-learning setup.
