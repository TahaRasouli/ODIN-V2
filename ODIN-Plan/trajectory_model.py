"""Ego-only candidate trajectory generation, kept separate from the planner (which
scores/selects among the candidates -- see planner_model.py) so a future learned planner
can be swapped in without touching this module.

Reuses LocalEncoder/GlobalInteractor/EgoTrajectoryHead from models/ via plain import --
those files are never modified. The sanitize/rotate/encode glue below mirrors
models/cvae.py's CVAE.forward()/_ego_trajectory_step() (read there for the original,
already-validated behavior this is intentionally kept in sync with), reimplemented here
as new, independent code per this session's isolation requirement -- ODIN-Plan does not
import from or edit models/cvae.py.
"""
import os
import sys

import torch
import torch.nn as nn

_ODIN_V2_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ODIN_V2_ROOT not in sys.path:
    sys.path.insert(0, _ODIN_V2_ROOT)

from models.local_encoder import LocalEncoder  # noqa: E402
from models.global_interactor import GlobalInteractor  # noqa: E402
from models.ego_trajectory_head import EgoTrajectoryHead  # noqa: E402


class EgoTrajectoryModel(nn.Module):
    """Given a batch, produces (context, y_hat_lanes, candidate_paths_body) -- one
    generated trajectory per available candidate lane for ego, for every scene in the
    batch. Does NOT select among them (no GT-based argmin) -- that's the planner's job,
    and at real inference time there's no GT to argmin against anyway.
    """

    def __init__(self, historical_steps: int = 10, future_steps: int = 20,
                 embed_dim: int = 128, rotate: bool = True):
        super().__init__()
        self.historical_steps = historical_steps
        self.future_steps = future_steps
        self.rotate = rotate

        self.local_encoder = LocalEncoder(
            historical_steps=historical_steps,
            node_dim=8, edge_dim=2, embed_dim=embed_dim,
            num_heads=8, dropout=0.1, num_temporal_layers=4,
            local_radius=30.0)

        self.global_interactor = GlobalInteractor(
            historical_steps=historical_steps,
            embed_dim=embed_dim, edge_dim=2,
            num_heads=8, num_layers=3, dropout=0.1)

        self.ego_trajectory_head = EgoTrajectoryHead(
            embed_dim=embed_dim, path_points=10, future_steps=future_steps)

    def load_from_cvae_checkpoint(self, ckpt_path: str, map_location="cpu"):
        """Loads local_encoder/global_interactor/ego_trajectory_head weights out of a
        full CVAE lightning checkpoint (models/cvae.py), by module-prefix filtering --
        does not need the CVAE class itself, just its saved state_dict."""
        ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=False)
        full_state = ckpt["state_dict"] if "state_dict" in ckpt else ckpt

        for prefix, module in (("local_encoder.", self.local_encoder),
                                ("global_interactor.", self.global_interactor),
                                ("ego_trajectory_head.", self.ego_trajectory_head)):
            sub_state = {k[len(prefix):]: v for k, v in full_state.items() if k.startswith(prefix)}
            if not sub_state:
                raise ValueError(f"No weights found for prefix '{prefix}' in {ckpt_path} -- "
                                  f"was this checkpoint saved from a CVAE that has an "
                                  f"ego_trajectory_head (i.e. from after that feature was added)?")
            module.load_state_dict(sub_state)

    def _encode(self, data):
        """Mirrors CVAE.forward()'s sanitize + rotate_mat + encoder calls. Does not
        touch/require data.y (future ground truth) -- this module only generates
        candidates, it never scores them against GT."""
        device = next(self.parameters()).device

        if hasattr(data, 'x'):
            data.x = torch.clamp(torch.nan_to_num(data.x, nan=0.0, posinf=0.0, neginf=0.0), min=-1000.0, max=1000.0)
        if hasattr(data, 'positions'):
            data.positions = torch.clamp(torch.nan_to_num(data.positions, nan=0.0, posinf=0.0, neginf=0.0), min=-1000.0, max=1000.0)
        if hasattr(data, 'velocities'):
            data.velocities = torch.clamp(torch.nan_to_num(data.velocities, nan=0.0, posinf=0.0, neginf=0.0), min=-50.0, max=50.0)
        if hasattr(data, 'accelerations'):
            data.accelerations = torch.clamp(torch.nan_to_num(data.accelerations, nan=0.0, posinf=0.0, neginf=0.0), min=-20.0, max=20.0)
        if hasattr(data, 'lane_vectors'):
            data.lane_vectors = torch.nan_to_num(data.lane_vectors, nan=0.0, posinf=0.0, neginf=0.0)

        if self.rotate:
            angles = getattr(data, 'rotate_angles', torch.zeros(data.num_nodes, device=device))
            angles = torch.nan_to_num(angles, nan=0.0)

            rotate_mat = torch.empty(data.num_nodes, 2, 2, device=device)
            sin_vals = torch.sin(angles)
            cos_vals = torch.cos(angles)
            rotate_mat[:, 0, 0] = cos_vals; rotate_mat[:, 0, 1] = -sin_vals
            rotate_mat[:, 1, 0] = sin_vals; rotate_mat[:, 1, 1] = cos_vals
            data['rotate_mat'] = rotate_mat
        else:
            data['rotate_mat'] = None

        local_embed = self.local_encoder(data=data)
        context = self.global_interactor(data=data, local_embed=local_embed)
        return context

    def _masked_ego_context(self, data):
        """Mirrors models/cvae.py's CVAE._masked_ego_context exactly (read there for the
        full rationale) -- reimplemented here as new, independent code per this session's
        isolation requirement, kept in sync with the original, already-validated
        behavior. ego_trajectory_head was trained on this masked context (real current
        speed/position + real cross-agent/lane interaction, but ego's own historical
        *pattern* replaced by a constant-velocity extrapolation), not the raw context
        _encode() produces -- feeding it the raw context here would be a train/inference
        mismatch for this head specifically.
        """
        device = next(self.parameters()).device
        ego_rows = data.ptr[:-1]
        masked_data = data.clone()

        last_x = masked_data.x[ego_rows, -1:, :]
        last_vel = masked_data.velocities[ego_rows, self.historical_steps - 1:self.historical_steps, :]
        last_pos = masked_data.positions[ego_rows, self.historical_steps - 1:self.historical_steps, :]

        masked_data.x[ego_rows] = last_x.expand(-1, self.historical_steps, -1)
        masked_data.x[ego_rows, 0] = 0.0
        masked_data.velocities[ego_rows, :self.historical_steps] = last_vel.expand(-1, self.historical_steps, -1)
        masked_data.accelerations[ego_rows, :self.historical_steps] = 0.0

        steps_back = torch.arange(self.historical_steps - 1, -1, -1, device=device).view(1, -1, 1)
        masked_data.positions[ego_rows, :self.historical_steps] = last_pos - steps_back * last_x

        local_embed = self.local_encoder(data=masked_data)
        context_masked = self.global_interactor(data=masked_data, local_embed=local_embed)
        return context_masked[ego_rows]

    def forward(self, data):
        """Returns (context, y_hat_lanes, candidate_paths_body, ego_rows).
        y_hat_lanes / candidate_paths_body: [G, C, T, 2] and [G, C, P, 2], frame B
        (same per-node-rotated frame CVAEDecoder's targets live in -- see
        collision_and_near_miss_score's docstring in candidate_scorer.py for why this
        matters and where the scene-frame rotate-back happens instead, in planner_model.py).
        """
        context = self._encode(data)

        ego_rows = data.ptr[:-1]
        G = ego_rows.size(0)

        candidate_paths = torch.clamp(
            torch.nan_to_num(data.ego_candidate_paths, nan=0.0, posinf=0.0, neginf=0.0),
            min=-1000.0, max=1000.0)
        _, C, P, _ = candidate_paths.shape

        ego_rotate_mat = data.rotate_mat[ego_rows]
        candidate_paths_body = torch.bmm(
            candidate_paths.reshape(G, C * P, 2), ego_rotate_mat).reshape(G, C, P, 2)

        ego_context_masked = self._masked_ego_context(data)
        y_hat_lanes = self.ego_trajectory_head(ego_context_masked, candidate_paths_body)
        y_hat_lanes = torch.clamp(y_hat_lanes, min=-1000.0, max=1000.0)  # [G, C, future_steps, 2]

        return context, y_hat_lanes, candidate_paths_body, ego_rows
