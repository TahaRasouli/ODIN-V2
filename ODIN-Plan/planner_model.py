"""Rule-based candidate selector -- kept separate from trajectory_model.py (which only
generates candidates, never picks among them) so a future learned planner can implement
the same select(...) interface without the trajectory side changing.
"""
import torch

from candidate_scorer import score_candidates


class RuleBasedPlanner:
    """Scores each of ego's candidate trajectories on progress/collision/comfort/
    speed-feasibility (candidate_scorer.py) and picks the argmax. No learnable
    parameters -- a plain object, not an nn.Module.
    """

    def __init__(self, historical_steps: int = 10, future_steps: int = 20,
                 dt: float = 0.1, **score_kwargs):
        self.historical_steps = historical_steps
        self.future_steps = future_steps
        self.dt = dt
        self.score_kwargs = score_kwargs

    @torch.no_grad()
    def select(self, data, ego_rows: torch.Tensor, y_hat_lanes: torch.Tensor,
               candidate_mask: torch.Tensor):
        """y_hat_lanes: [G, C, T, 2], frame B (as produced by EgoTrajectoryModel).
        Returns (selected_idx [G], scores [G, C])."""
        G, C, T, _ = y_hat_lanes.shape

        # Rotate frame B -> scene-frame-absolute for the collision/near-miss term, which
        # must be compared against data.positions/data.velocities (shared scene frame).
        # Same bmm-reshape rotate-back pattern as models/cvae.py's _velocity_head_step,
        # generalized from one trajectory to C candidates -- forced float32, autocast
        # disabled: this codebase has a documented past incident of silent precision
        # corruption from raw position data under fp16, new geometry code must not repeat it.
        with torch.autocast(device_type=y_hat_lanes.device.type, enabled=False):
            y_hat_detached = y_hat_lanes.detach().float()
            rotate_mat = data.rotate_mat[ego_rows].float()
            cand_traj_scene_rel = torch.bmm(
                y_hat_detached.reshape(G, C * T, 2), rotate_mat.transpose(1, 2)
            ).reshape(G, C, T, 2)
            ego_pos_t9 = data.positions[ego_rows, self.historical_steps - 1].float()
            cand_traj_scene_abs = ego_pos_t9.view(G, 1, 1, 2) + cand_traj_scene_rel

            scores = score_candidates(
                y_hat_detached, cand_traj_scene_abs, candidate_mask, data, ego_rows,
                self.historical_steps, self.future_steps, dt=self.dt, **self.score_kwargs)

        selected_idx = scores.argmax(dim=1)
        return selected_idx, scores
