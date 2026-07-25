from typing import Tuple

import torch


def derive_headings(full_positions: torch.Tensor) -> torch.Tensor:
    """Backward-difference heading (atan2) from consecutive positions.

    full_positions: [..., T+1, 2] -> returns [..., T] headings, where
    heading[t] is derived from full_positions[t+1] - full_positions[t].
    """
    deltas = full_positions[..., 1:, :] - full_positions[..., :-1, :]
    return torch.atan2(deltas[..., 1], deltas[..., 0])


def _obb_axes(heading: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    cos_h = torch.cos(heading)
    sin_h = torch.sin(heading)
    u = torch.stack([cos_h, sin_h], dim=-1)
    v = torch.stack([-sin_h, cos_h], dim=-1)
    return u, v


def sat_collide(center_a: torch.Tensor, heading_a: torch.Tensor, extents_a: torch.Tensor,
                 center_b: torch.Tensor, heading_b: torch.Tensor, extents_b: torch.Tensor) -> torch.Tensor:
    """4-axis projected-radius SAT test between two oriented boxes (broadcastable).

    center_*: [..., 2], heading_*: [...], extents_*: [..., 2] (length, width).
    Returns a bool tensor of shape [...] (broadcast of all inputs).
    """
    u_a, v_a = _obb_axes(heading_a)
    u_b, v_b = _obb_axes(heading_b)
    hl_a, hw_a = extents_a[..., 0] / 2, extents_a[..., 1] / 2
    hl_b, hw_b = extents_b[..., 0] / 2, extents_b[..., 1] / 2

    d = center_b - center_a
    separated = torch.zeros_like(hl_a, dtype=torch.bool)
    for axis in (u_a, v_a, u_b, v_b):
        proj = (d * axis).sum(dim=-1).abs()
        r_a = hl_a * (u_a * axis).sum(dim=-1).abs() + hw_a * (v_a * axis).sum(dim=-1).abs()
        r_b = hl_b * (u_b * axis).sum(dim=-1).abs() + hw_b * (v_b * axis).sum(dim=-1).abs()
        separated = separated | (proj > (r_a + r_b))
    return ~separated


@torch.no_grad()
def extract_blocking_agent_features(data, ego_rows: torch.Tensor, ego_traj_scene_abs: torch.Tensor,
                                     historical_steps: int, future_steps: int,
                                     broad_phase_radius: float = 30.0,
                                     min_extent: float = 0.5, max_extent: float = 30.0
                                     ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Find the single nearest-in-time agent ahead and behind ego's generated trajectory,
    via oriented-bbox collision, per scene. Returns (ahead_feats[G,7], behind_feats[G,7]).

    Feature layout per slot: [presence, rel_pos_x, rel_pos_y, rel_vel_x, rel_vel_y,
    candidate_speed_now, ttc_frac].

    Runs under no_grad (deterministic label construction) and forces float32 throughout,
    since this codebase has already had one silent-gradient incident from raw position/
    velocity values overflowing fp16 precision -- new geometry on raw data must not repeat it.
    """
    device = ego_traj_scene_abs.device
    G = ego_rows.size(0)
    T = future_steps

    positions = torch.nan_to_num(data.positions, nan=0.0).float()
    velocities = torch.nan_to_num(data.velocities, nan=0.0).float()
    extents = torch.clamp(torch.nan_to_num(data.extents, nan=0.0).float(), min=min_extent, max=max_extent)
    padding = data.padding_mask
    ego_traj_scene_abs = ego_traj_scene_abs.float()

    ahead_feats = torch.zeros(G, 7, device=device)
    behind_feats = torch.zeros(G, 7, device=device)

    ptr = data.ptr
    for s in range(G):
        ego_row = ego_rows[s]
        lo, hi = int(ptr[s]), int(ptr[s + 1])
        cand_rows = torch.arange(lo + 1, hi, device=device)
        if cand_rows.numel() == 0:
            continue

        ego_future = ego_traj_scene_abs[s]  # [T, 2]
        ego_last_hist = positions[ego_row, historical_steps - 1]  # [2]
        ego_full = torch.cat([ego_last_hist.unsqueeze(0), ego_future], dim=0)  # [T+1, 2]
        ego_heading = derive_headings(ego_full)  # [T]

        cand_future = positions[cand_rows, historical_steps:historical_steps + T]  # [A, T, 2]
        cand_last_hist = positions[cand_rows, historical_steps - 1]  # [A, 2]
        cand_full = torch.cat([cand_last_hist.unsqueeze(1), cand_future], dim=1)  # [A, T+1, 2]
        cand_heading = derive_headings(cand_full)  # [A, T]

        ego_extents = extents[ego_row]  # [2]
        cand_extents = extents[cand_rows]  # [A, 2]

        d = cand_future - ego_future.unsqueeze(0)  # [A, T, 2]
        dist = torch.norm(d, dim=-1)  # [A, T]

        collide = sat_collide(
            ego_future.unsqueeze(0).expand(cand_rows.size(0), -1, -1), ego_heading.unsqueeze(0).expand(cand_rows.size(0), -1),
            ego_extents.view(1, 1, 2).expand(cand_rows.size(0), T, -1),
            cand_future, cand_heading, cand_extents.unsqueeze(1).expand(-1, T, -1),
        )  # [A, T]

        cand_future_valid = ~padding[cand_rows, historical_steps:historical_steps + T]  # [A, T]
        ego_future_valid = ~padding[ego_row, historical_steps:historical_steps + T]  # [T]
        valid = cand_future_valid & ego_future_valid.unsqueeze(0)

        qualifies = collide & (dist <= broad_phase_radius) & valid  # [A, T]
        if not bool(qualifies.any()):
            continue

        t_idx = torch.arange(T, device=device).unsqueeze(0).expand(cand_rows.size(0), -1)
        first_t = torch.where(qualifies, t_idx, torch.full_like(t_idx, T + 1)).min(dim=1).values  # [A]
        has_hit = first_t <= T - 1
        if not bool(has_hit.any()):
            continue

        hit_rows = cand_rows[has_hit]
        hit_first_t = first_t[has_hit]

        cand_pos_at_hit = positions[hit_rows, historical_steps + hit_first_t]  # [H, 2]
        ego_pos_at_hit = ego_future[hit_first_t]  # [H, 2]
        rel_pos = cand_pos_at_hit - ego_pos_at_hit  # [H, 2]

        ego_heading_at_hit = ego_heading[hit_first_t]  # [H]
        ego_dir = torch.stack([torch.cos(ego_heading_at_hit), torch.sin(ego_heading_at_hit)], dim=-1)  # [H, 2]
        side = (rel_pos * ego_dir).sum(dim=-1)  # [H], >0 = ahead, <=0 = behind

        cand_vel_at_hit = velocities[hit_rows, historical_steps + hit_first_t]  # [H, 2]
        ego_vel_at_hit = velocities[ego_row, historical_steps + hit_first_t]  # [H, 2]
        rel_vel = cand_vel_at_hit - ego_vel_at_hit  # [H, 2]
        cand_speed_now = torch.norm(velocities[hit_rows, historical_steps - 1], dim=-1)  # [H]
        ttc_frac = hit_first_t.float() / T

        for label, mask, feats in (("ahead", side > 0, ahead_feats), ("behind", side <= 0, behind_feats)):
            if not bool(mask.any()):
                continue
            local_idx = torch.where(mask)[0]
            best_local = local_idx[hit_first_t[local_idx].argmin()]
            feats[s, 0] = 1.0
            feats[s, 1:3] = rel_pos[best_local]
            feats[s, 3:5] = rel_vel[best_local]
            feats[s, 5] = cand_speed_now[best_local]
            feats[s, 6] = ttc_frac[best_local]

    return ahead_feats, behind_feats
