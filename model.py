# model.py
import torch
import torch.nn as nn

class DeepSetsRSSILoc(nn.Module):
    """
    DeepSets over stations:
    per-station feature = [embedding(station_id), rssi]
    masked mean pooling, then regress (x_east, y_north, z_up) in meters
    """
    def __init__(
        self,
        num_stations: int,
        emb_dim: int = 16,
        point_dim: int = 64,
        hidden_dim: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.emb = nn.Embedding(num_stations, emb_dim)

        self.point_mlp = nn.Sequential(
            nn.Linear(emb_dim + 1, point_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(point_dim, point_dim),
            nn.ReLU(inplace=True),
        )

        self.global_mlp = nn.Sequential(
            nn.Linear(point_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, station_ids, rssi, mask):
        """
        station_ids: (B,N) long
        rssi:        (B,N) float
        mask:        (B,N) float {0,1}
        """
        e = self.emb(station_ids)                     # (B,N,emb)
        x = torch.cat([e, rssi.unsqueeze(-1)], -1)    # (B,N,emb+1)

        p = self.point_mlp(x)                         # (B,N,point_dim)

        m = mask.unsqueeze(-1)                        # (B,N,1)
        p = p * m
        denom = m.sum(dim=1).clamp_min(1.0)           # (B,1)
        g = p.sum(dim=1) / denom                      # (B,point_dim)

        return self.global_mlp(g)                     # (B,3)
