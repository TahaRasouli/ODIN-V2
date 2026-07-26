"""Pure, rule-based scoring functions for ranking ego's candidate lane trajectories.

No learnable parameters. Mirrors the style of models/collision_geometry.py (which this
module imports from, read-only) -- kept separate from trajectory generation so a future
learned planner can implement the same scoring interface without touching how candidates
are generated.
"""
import os
import sys
from typing import Tuple

import torch

_ODIN_V2_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ODIN_V2_ROOT not in sys.path:
    sys.path.insert(0, _ODIN_V2_ROOT)

from models.collision_geometry import sat_collide, derive_headings  # noqa: E402


def derive_kinematics(y_hat_lanes: torch.Tensor, dt: float = 0.1) -> Tuple[torch.Tensor, torch.Tensor]:
    """y_hat_lanes: [..., T, 2] -- candidates that start at the implicit [0,0] origin
    (true in frame B, see trajectory_model.EgoTrajectoryModel, since data.y is stored
    relative to ego's own t9 position and the per-node rotation is about that same
    origin -- no translation, so no rotate-back is needed for pure kinematics).

    Returns (speed[..., T], accel[..., T-1]) in true m/s / m/s^2, index-aligned with
    future timestep t the same way data.velocities is (speed[t] uses the delta from
    t-1 to t, with t=0 using the implicit [0,0] start).
    """
    zeros = torch.zeros_like(y_hat_lanes[..., :1, :])
    full = torch.cat([zeros, y_hat_lanes], dim=-2)  # [..., T+1, 2]
    vel = (full[..., 1:, :] - full[..., :-1, :]) / dt  # [..., T, 2]
    speed = torch.norm(vel, dim=-1)  # [..., T]
    accel_vec = (vel[..., 1:, :] - vel[..., :-1, :]) / dt  # [..., T-1, 2]
    accel = torch.norm(accel_vec, dim=-1)  # [..., T-1]
    return speed, accel


def progress_score(y_hat_lanes: torch.Tensor) -> torch.Tensor:
    """[..., T, 2] -> [...]. Net displacement magnitude from the implicit [0,0] start
    to the candidate's endpoint."""
    return torch.norm(y_hat_lanes[..., -1, :], dim=-1)


def comfort_penalty(y_hat_lanes: torch.Tensor, dt: float = 0.1) -> torch.Tensor:
    """[..., T, 2] -> [...]. Mean squared acceleration magnitude."""
    _, accel = derive_kinematics(y_hat_lanes, dt)
    return (accel ** 2).mean(dim=-1)


def speed_feasibility_penalty(y_hat_lanes: torch.Tensor, dt: float = 0.1,
                               max_speed: float = 25.0) -> torch.Tensor:
    """[..., T, 2] -> [...]. Penalizes implied speed exceeding a generous physical bound
    (25 m/s ~ 90 km/h default)."""
    speed, _ = derive_kinematics(y_hat_lanes, dt)
    excess = torch.clamp(speed - max_speed, min=0.0)
    return (excess ** 2).mean(dim=-1)


@torch.no_grad()
def collision_and_near_miss_score(data, ego_rows: torch.Tensor, cand_traj_scene_abs: torch.Tensor,
                                   cand_mask: torch.Tensor, historical_steps: int, future_steps: int,
                                   dt: float = 0.1, broad_phase_radius: float = 30.0,
                                   near_miss_radius: float = 10.0,
                                   min_extent: float = 0.5, max_extent: float = 30.0,
                                   ) -> Tuple[torch.Tensor, torch.Tensor]:
    """cand_traj_scene_abs: [G, C, T, 2], SCENE frame, absolute (already rotated back by
    the caller -- see planner_model.py; must NOT be frame B, since this is compared
    against data.positions/data.velocities which live in the shared per-scene frame).
    cand_mask: [G, C] bool.

    Returns (hard_penalty[G,C] in [0,1], near_miss_penalty[G,C] clamped >=0), both
    zero for masked-out candidate slots' *contribution* (the caller masks the final
    combined score separately).

    hard_penalty: extends the same per-scene oriented-bbox SAT-collision loop used in
    collision_geometry.extract_blocking_agent_features, but broadcasts across all C
    candidates via unsqueeze (no nested Python loop -- C*A*T is trivial) instead of being
    built around a single trajectory. Bounded (has_hit * (1 - t_hit/T)) rather than a raw
    reciprocal-TTC, so it can't spike and dominate a weighted combination regardless of
    chosen weights.

    near_miss_penalty: a closing_speed/distance "danger rate" for cases with no direct
    box overlap -- the hard-collision SAT check already implicitly reflects both parties'
    true (nonlinear) future velocity profiles (frame-by-frame position deltas), but gives
    no signal for a close, fast near-miss that never technically overlaps. This term is
    what "incorporates velocity" beyond what the SAT loop already does.

    Runs under no_grad, forces float32 throughout -- this codebase has a documented past
    incident of silent gradient/precision corruption from raw position data under fp16;
    new geometry code on raw data must not repeat it.
    """
    device = cand_traj_scene_abs.device
    G, C, T, _ = cand_traj_scene_abs.shape

    positions = torch.nan_to_num(data.positions, nan=0.0).float()
    velocities = torch.nan_to_num(data.velocities, nan=0.0).float()
    extents = torch.clamp(torch.nan_to_num(data.extents, nan=0.0).float(), min=min_extent, max=max_extent)
    padding = data.padding_mask
    cand_traj_scene_abs = cand_traj_scene_abs.float()

    hard_penalty = torch.zeros(G, C, device=device)
    near_miss_penalty = torch.zeros(G, C, device=device)

    ptr = data.ptr
    for s in range(G):
        ego_row = ego_rows[s]
        lo, hi = int(ptr[s]), int(ptr[s + 1])
        other_rows = torch.arange(lo + 1, hi, device=device)
        if other_rows.numel() == 0:
            continue

        ego_future = cand_traj_scene_abs[s]  # [C, T, 2]
        ego_last_hist = positions[ego_row, historical_steps - 1]  # [2]
        ego_full = torch.cat([ego_last_hist.view(1, 1, 2).expand(C, 1, 2), ego_future], dim=1)  # [C, T+1, 2]
        ego_heading = derive_headings(ego_full)  # [C, T]
        ego_vel = (ego_full[:, 1:, :] - ego_full[:, :-1, :]) / dt  # [C, T, 2]

        other_future = positions[other_rows, historical_steps:historical_steps + T]  # [A, T, 2]
        other_last_hist = positions[other_rows, historical_steps - 1]  # [A, 2]
        other_full = torch.cat([other_last_hist.unsqueeze(1), other_future], dim=1)  # [A, T+1, 2]
        other_heading = derive_headings(other_full)  # [A, T]
        other_vel = velocities[other_rows, historical_steps:historical_steps + T]  # [A, T, 2]

        ego_extents = extents[ego_row]  # [2]
        other_extents = extents[other_rows]  # [A, 2]
        A = other_rows.size(0)

        # Broadcast [C,1,T,...] against [1,A,T,...] -> [C,A,T,...] throughout; sat_collide's
        # internal ops are all broadcast-safe (see collision_geometry.py), no expand() needed.
        ego_future_b = ego_future.unsqueeze(1)          # [C,1,T,2]
        ego_heading_b = ego_heading.unsqueeze(1)         # [C,1,T]
        ego_extents_b = ego_extents.view(1, 1, 1, 2)     # [1,1,1,2]
        other_future_b = other_future.unsqueeze(0)       # [1,A,T,2]
        other_heading_b = other_heading.unsqueeze(0)     # [1,A,T]
        other_extents_b = other_extents.view(1, A, 1, 2)  # [1,A,1,2]

        collide = sat_collide(ego_future_b, ego_heading_b, ego_extents_b,
                               other_future_b, other_heading_b, other_extents_b)  # [C,A,T]

        rel_pos = other_future_b - ego_future_b  # [C,A,T,2]
        dist = torch.norm(rel_pos, dim=-1)  # [C,A,T]

        other_future_valid = ~padding[other_rows, historical_steps:historical_steps + T]  # [A,T]
        ego_future_valid = ~padding[ego_row, historical_steps:historical_steps + T]  # [T]
        valid = other_future_valid & ego_future_valid.unsqueeze(0)  # [A,T], broadcasts vs [C,A,T]

        qualifies = collide & (dist <= broad_phase_radius) & valid  # [C,A,T]

        t_idx = torch.arange(T, device=device).view(1, 1, T)
        first_t = torch.where(qualifies, t_idx.expand(C, A, T),
                               torch.full((C, A, T), T + 1, device=device)).amin(dim=(1, 2))  # [C]
        has_hit = first_t <= T - 1
        hard_penalty[s] = has_hit.float() * torch.clamp(1.0 - first_t.float() / T, min=0.0, max=1.0)

        rel_vel = other_vel.unsqueeze(0) - ego_vel.unsqueeze(1)  # [C,A,T,2]
        eps = 1e-3
        closing_speed = -(rel_pos * rel_vel).sum(dim=-1) / (dist + eps)  # [C,A,T], >0 = approaching
        near_band = (dist < near_miss_radius) & (closing_speed > 0) & valid
        danger = torch.where(near_band, closing_speed / (dist + eps), torch.zeros_like(closing_speed))
        near_miss_penalty[s] = danger.amax(dim=(1, 2)).clamp(min=0.0, max=10.0)

    return hard_penalty, near_miss_penalty


def score_candidates(y_hat_lanes: torch.Tensor, cand_traj_scene_abs: torch.Tensor,
                      cand_mask: torch.Tensor, data, ego_rows: torch.Tensor,
                      historical_steps: int, future_steps: int, dt: float = 0.1,
                      w_progress: float = 1.0, w_collision: float = 10.0, w_near_miss: float = 2.0,
                      w_comfort: float = 0.05, w_speed: float = 0.5,
                      max_speed: float = 25.0) -> torch.Tensor:
    """Combines all terms into scores[G,C] (higher = better). y_hat_lanes: frame B
    (for kinematics/progress/comfort). cand_traj_scene_abs: scene frame, absolute
    (for collision/near-miss, already rotated back by the caller). Masked-invalid
    candidate slots are set to -inf so they're never selected by argmax.

    Weights are deliberately not tuned analytically -- see the plan doc: use the
    rule-based-vs-GT agreement metric (evaluate_planner.py) to tune them empirically.
    """
    progress = progress_score(y_hat_lanes)
    comfort = comfort_penalty(y_hat_lanes, dt)
    speed_pen = speed_feasibility_penalty(y_hat_lanes, dt, max_speed)
    hard_pen, near_miss_pen = collision_and_near_miss_score(
        data, ego_rows, cand_traj_scene_abs, cand_mask, historical_steps, future_steps, dt=dt)

    scores = (w_progress * progress
              - w_collision * hard_pen
              - w_near_miss * near_miss_pen
              - w_comfort * comfort
              - w_speed * speed_pen)
    scores = torch.nan_to_num(scores, nan=-1e9, posinf=-1e9, neginf=-1e9)
    scores = scores.masked_fill(~cand_mask, float('-inf'))
    return scores
