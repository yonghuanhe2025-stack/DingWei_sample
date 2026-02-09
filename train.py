# train.py
import os
import random
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from dataset import RSSILocDataset, save_meta
from model import DeepSetsRSSILoc


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_one_scene(
    data_path: str,
    out_dir: str,
    missing_rssi: float = -100.0,
    max_stations: int = 100,
    batch_size: int = 64,
    epochs: int = 200,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    val_ratio: float = 0.2,
    seed: int = 42,
    device: str = None,
):
    set_seed(seed)
    os.makedirs(out_dir, exist_ok=True)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    ds = RSSILocDataset(
        path=data_path,
        missing_rssi=missing_rssi,
        max_stations=max_stations,
        frame=None,
        station_cols=None,
        normalize_rssi=True,
    )

    n_total = len(ds)
    n_val = max(1, int(n_total * val_ratio))
    n_train = n_total - n_val
    train_ds, val_ds = random_split(ds, [n_train, n_val], generator=torch.Generator().manual_seed(seed))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, drop_last=False)

    model = DeepSetsRSSILoc(num_stations=ds.N, emb_dim=16, point_dim=64, hidden_dim=128, dropout=0.1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val = float("inf")
    best_path = os.path.join(out_dir, "best.pt")
    meta_path = os.path.join(out_dir, "meta.json")

    save_meta(ds.export_meta(), meta_path)

    @torch.no_grad()
    def eval_val():
        model.eval()
        losses = []
        for batch in val_loader:
            station_ids = batch["station_ids"].to(device)
            rssi = batch["rssi"].to(device)
            mask = batch["mask"].to(device)
            y = batch["y"].to(device)

            pred = model(station_ids, rssi, mask)
            loss = F.smooth_l1_loss(pred, y)
            losses.append(loss.item())
        return float(np.mean(losses)) if losses else float("inf")

    for ep in range(1, epochs + 1):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {ep}/{epochs}", leave=False)
        for batch in pbar:
            station_ids = batch["station_ids"].to(device)
            rssi = batch["rssi"].to(device)
            mask = batch["mask"].to(device)
            y = batch["y"].to(device)

            pred = model(station_ids, rssi, mask)
            loss = F.smooth_l1_loss(pred, y)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

            pbar.set_postfix(loss=f"{loss.item():.4f}")

        val_loss = eval_val()
        print(f"[Epoch {ep}] val_loss(m) = {val_loss:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save({"model": model.state_dict()}, best_path)
            print(f"  ✅ saved best: {best_path} (val={best_val:.4f} m)")

    print(f"Done. Best val loss = {best_val:.4f} m")
    print(f"Meta saved: {meta_path}")
    return best_path, meta_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="CSV file for ONE scene")
    ap.add_argument("--out", default="checkpoints/scene", help="output directory")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()

    train_one_scene(
        data_path=args.data,
        out_dir=args.out,
        epochs=args.epochs,
        batch_size=args.batch,
    )
