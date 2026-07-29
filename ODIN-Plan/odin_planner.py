"""AbstractPlanner adapter wiring EgoTrajectoryModel (trajectory generation) +
RuleBasedPlanner (candidate selection) + OnlineFeaturizer (live-state -> TemporalData)
into nuPlan's real closed-loop simulator.

Frame chain, since this is the one place in ODIN-Plan that has to go all the way back to
real map coordinates (everything else here only ever operates in "frame A" -- see
trajectory_model.py/planner_model.py, which stop at what they call "scene_abs", i.e. frame
A's absolute coordinates, since scoring only ever compares against data.positions/data.y
which are ALSO frame A):
  1. model output (frame B, per-node rotate_mat from data.rotate_angles)
       -> frame A relative:  bmm(y_hat, rotate_mat.transpose(1,2))          [same as
          planner_model.py's select() already does]
  2. frame A relative -> frame A absolute: + positions[ego, historical_steps-1]
  3. frame A absolute -> TRUE GLOBAL map frame: origin + (frame_A_abs) @ rot.T, using the
     SAME origin/theta the featurizer computed this step (stored on the TemporalData as
     data.origin/data.theta) -- step 3 is the one nothing else in this codebase needed
     before, since nothing else had to hand coordinates back to a real simulator.

Timestamp/velocity note: EgoTrajectoryHead's position outputs are NOT affected by the
dt=0.1-vs-real-0.05s convention bug (see online_featurizer.py's module docstring and this
session's dt investigation) -- they're plain recorded position deltas with no dt division
involved. So real-world-correct velocities for the EgoStates handed back to the simulator
come from finite-differencing the output positions by the TRUE native interval (0.05s,
empirically confirmed), not the model's internal dt=0.1 assumption. Using 0.1 here would
tell the simulator ego covers real distances over twice the real time, i.e. command ego at
half its intended speed.
"""
import math
import os
import sys

import numpy as np
import torch
from torch_geometric.data import Batch

from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.planner.abstract_planner import (
    AbstractPlanner,
    PlannerInitialization,
    PlannerInput,
)
from nuplan.planning.simulation.trajectory.abstract_trajectory import AbstractTrajectory
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory

_ODIN_V2_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ODIN_V2_ROOT not in sys.path:
    sys.path.insert(0, _ODIN_V2_ROOT)

from trajectory_model import EgoTrajectoryModel  # noqa: E402
from planner_model import RuleBasedPlanner  # noqa: E402
from online_featurizer import OnlineFeaturizer  # noqa: E402


class OdinPlanner(AbstractPlanner):
    requires_scenario: bool = False

    def __init__(self, ckpt_path: str, historical_steps: int = 10, future_steps: int = 20,
                 model_dt: float = 0.1, real_dt: float = 0.05, device: str = "cuda",
                 planner_kwargs: dict = None, use_rule_based_planner: bool = True):
        self.historical_steps = historical_steps
        self.future_steps = future_steps
        self.real_dt = real_dt  # TRUE native sample interval -- used only for building
                                 # real EgoState timestamps/velocities, never fed to the model
        self.device = torch.device(device)
        # Diagnostic switch: when False, skip RuleBasedPlanner's scoring entirely and just
        # take the first available lane candidate as-is. Isolates EgoTrajectoryHead's own
        # generated shape (does IT show any agent-awareness/avoidance at all, via the
        # implicit ego_context_masked pooled-attention signal) from RuleBasedPlanner's
        # candidate SELECTION -- since collision avoidance today is entirely the planner's
        # job (candidate_scorer.py), not something EgoTrajectoryHead is explicitly trained
        # to encode, this tells us whether a bad selection is compounding an already-bad
        # (agent-blind) set of candidates, or whether some candidates are fine and the
        # planner is picking badly among them.
        self.use_rule_based_planner = use_rule_based_planner

        self.trajectory_model = EgoTrajectoryModel(historical_steps=historical_steps,
                                                     future_steps=future_steps)
        self.trajectory_model.load_from_cvae_checkpoint(ckpt_path, map_location=device)
        self.trajectory_model.to(self.device).eval()

        self.rule_planner = RuleBasedPlanner(historical_steps=historical_steps,
                                              future_steps=future_steps, dt=model_dt,
                                              **(planner_kwargs or {}))
        # model_dt (0.1) matches the training-time convention, NOT real_dt -- the featurizer
        # must replicate the same (mislabeled but internally-consistent) dt the checkpoint
        # was trained on for its own velocity/acceleration finite-differencing.
        self.featurizer = OnlineFeaturizer(historical_steps=historical_steps,
                                            future_steps=future_steps, dt=model_dt)

        self._map_api = None
        self._route_roadblock_ids = None
        self._vehicle_parameters = get_pacifica_parameters()

    def name(self) -> str:
        return "OdinPlanner" if self.use_rule_based_planner else "OdinTrajectoryOnlyPlanner"

    def observation_type(self):
        return DetectionsTracks

    def initialize(self, initialization: PlannerInitialization) -> None:
        self._map_api = initialization.map_api
        self._route_roadblock_ids = initialization.route_roadblock_ids

    @torch.no_grad()
    def compute_planner_trajectory(self, current_input: PlannerInput) -> AbstractTrajectory:
        history = current_input.history
        current_ego_state = history.ego_states[-1]

        data = self.featurizer.build_temporal_data(history, self._map_api)
        batch = Batch.from_data_list([data]).to(self.device)

        context, y_hat_lanes, candidate_paths_body, ego_rows = self.trajectory_model(batch)
        if self.use_rule_based_planner:
            selected_idx, _scores = self.rule_planner.select(
                batch, ego_rows, y_hat_lanes, batch.ego_candidate_mask)
        else:
            # Naive: first valid candidate per scene, no scoring at all -- isolates
            # EgoTrajectoryHead's raw generated shape from any selection logic.
            selected_idx = batch.ego_candidate_mask.float().argmax(dim=1)

        G = ego_rows.size(0)  # == 1 (single scene, online)
        chosen = y_hat_lanes[torch.arange(G, device=y_hat_lanes.device), selected_idx].float()  # [1,T,2] frame B

        # frame B -> frame A (relative), frame A (relative) -> frame A (absolute) -- same
        # bmm-rotate-back pattern planner_model.py's select() already uses internally.
        rotate_mat = batch.rotate_mat[ego_rows].float()
        frame_a_rel = torch.bmm(chosen, rotate_mat.transpose(1, 2))
        ego_pos_t9 = batch.positions[ego_rows, self.historical_steps - 1].float()
        frame_a_abs = ego_pos_t9.unsqueeze(1) + frame_a_rel  # [1,T,2]

        # frame A (absolute) -> TRUE global map frame, using this step's own origin/theta
        # (stored on the unbatched `data`, not `batch` -- single graph, no batch-indexing
        # needed).
        theta = float(data.theta)
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        rot_T = torch.tensor([[cos_t, sin_t], [-sin_t, cos_t]], dtype=torch.float32,
                              device=frame_a_abs.device)  # transpose of the forward rot
        origin = data.origin[0].float().to(frame_a_abs.device)
        global_xy = torch.matmul(frame_a_abs[0], rot_T) + origin  # [T,2]
        global_xy = global_xy.cpu().numpy()

        states = [current_ego_state]
        prev_xy = np.array([current_ego_state.center.x, current_ego_state.center.y], dtype=np.float64)
        prev_heading = current_ego_state.center.heading
        prev_time_us = current_ego_state.time_point.time_us
        step_us = int(round(self.real_dt * 1e6))

        for k in range(self.future_steps):
            xy = global_xy[k].astype(np.float64)
            delta = xy - prev_xy
            if np.linalg.norm(delta) > 1e-4:
                heading = math.atan2(delta[1], delta[0])
            else:
                heading = prev_heading  # avoid atan2(0,0) jitter when ego is ~stationary
            vel = delta / self.real_dt

            time_point = TimePoint(time_us=prev_time_us + step_us)
            state = EgoState.build_from_center(
                center=StateSE2(float(xy[0]), float(xy[1]), heading),
                center_velocity_2d=StateVector2D(float(vel[0]), float(vel[1])),
                center_acceleration_2d=StateVector2D(0.0, 0.0),
                tire_steering_angle=0.0,
                time_point=time_point,
                vehicle_parameters=self._vehicle_parameters,
            )
            states.append(state)
            prev_xy, prev_heading, prev_time_us = xy, heading, time_point.time_us

        return InterpolatedTrajectory(states)
