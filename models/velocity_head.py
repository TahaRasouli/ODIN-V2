import torch
import torch.nn as nn

from utils import init_weights


class VelocityHead(nn.Module):
    def __init__(self, embed_dim: int = 128, ego_traj_dim: int = 40, horizon: int = 10):
        super().__init__()
        in_dim = embed_dim + ego_traj_dim + 1 + 7 + 7  # context + traj + cur_speed + ahead + behind
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim, horizon))
        self.apply(init_weights)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return torch.clamp(self.mlp(features), min=0.0, max=50.0)
