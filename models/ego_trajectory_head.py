import torch
import torch.nn as nn

from utils import init_weights
from models.embedding import SingleInputEmbedding


class EgoTrajectoryHead(nn.Module):
    """Deterministic, per-lane trajectory generator for ego only. Generates one
    candidate trajectory per available (drivable) lane near ego, conditioned on
    ego's context and that lane's coordinates -- no latent sampling, no KLD."""

    def __init__(self, embed_dim: int = 128, path_points: int = 10, future_steps: int = 20):
        super().__init__()
        self.future_steps = future_steps
        self.lane_embed = SingleInputEmbedding(in_channel=path_points * 2, out_channel=embed_dim)
        self.generator = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim, future_steps * 2))
        self.apply(init_weights)

    def forward(self, ego_context: torch.Tensor, candidate_paths_body: torch.Tensor) -> torch.Tensor:
        """ego_context: [G, embed_dim]; candidate_paths_body: [G, C, path_points, 2]
        (frame B, i.e. already rotated the same way data.y is). Returns [G, C, future_steps, 2]."""
        G, C, P, _ = candidate_paths_body.shape
        lane_emb = self.lane_embed(candidate_paths_body.reshape(G, C, P * 2))
        gen_input = torch.cat([ego_context.unsqueeze(1).expand(-1, C, -1), lane_emb], dim=-1)
        return self.generator(gen_input).view(G, C, self.future_steps, 2)
