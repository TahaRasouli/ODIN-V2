"""Builds a single, UNBATCHED TemporalData sample from LIVE nuPlan simulation state
(a SimulationHistoryBuffer + map_api), for real closed-loop use inside OdinPlanner.

Mirrors nuplan_preprocessor.py's NuPlanHiVTPreprocessor.process_one() field-for-field
(read there for the original, already-validated offline behavior this is intentionally
kept in sync with) -- reimplemented here as new, independent code per this session's
ODIN-Plan isolation requirement (no edits to nuplan_preprocessor.py or datasets/).

Key differences from the offline path, since there is no future ground truth online:
  - `data.y` is never populated -- nothing on the inference path (EgoTrajectoryModel,
    RuleBasedPlanner, candidate_scorer) reads it; only training/eval-only code does.
  - `data.x`/`positions`/`velocities`/`accelerations`'s HISTORY portion ([:, :historical_steps])
    is built from real buffered history, exactly like the offline path.
  - Their FUTURE portion ([:, historical_steps:historical_steps+future_steps]) is real only
    for indices that don't exist online -- populated via _synthesize_future's constant-
    velocity extrapolation for OTHER agents only (never read for ego). This is a v1
    simplification: it ignores lane curvature, so curved-road interactions are misjudged
    in either direction. Upgrade path: feed the model's OWN multi-agent forecasts instead --
    a separate, later piece of work, not to be confused with VelocityHead's Stage 2 fine-tune
    (see memory odin-v2-velocity-head-training-curriculum, an unrelated decision).
  - `maneuver_labels` is omitted entirely: confirmed (models/cvae.py:223-349) to be used only
    inside CVAE.training_step/validation_step/self.decoder(...), never touched by
    LocalEncoder/GlobalInteractor/EgoTrajectoryHead/RuleBasedPlanner/candidate_scorer.
  - Degenerate-shape guarantees that datasets/nuplan_dataset.py::_sanitize() normally applies
    (empty lane_actor_index -> [2,0], etc.) are applied inline here, since the online path
    bypasses NuPlanHiVTDataset entirely.
"""
import os
import sys
from itertools import permutations
from typing import List, Optional, Tuple

import numpy as np
import torch
from shapely.geometry import LineString

from nuplan.common.actor_state.state_representation import Point2D
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer

_ODIN_V2_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ODIN_V2_ROOT not in sys.path:
    sys.path.insert(0, _ODIN_V2_ROOT)

from nuplan_preprocessor import RELEVANT_TRACKED_TYPES  # noqa: E402 -- read-only reuse, not edited
from utils import TemporalData  # noqa: E402


class OnlineFeaturizer:
    def __init__(self, historical_steps: int = 10, future_steps: int = 20, dt: float = 0.1,
                 local_radius: float = 30.0, lane_clip_radius: float = 30.0,
                 lane_resolution: float = 1.0, max_candidates: int = 6, path_points: int = 10):
        self.historical_steps = historical_steps
        self.future_steps = future_steps
        self.total_steps = historical_steps + future_steps
        self.dt = dt
        self.local_radius = local_radius
        self.lane_clip_radius = lane_clip_radius
        self.lane_resolution = lane_resolution
        self.max_candidates = max_candidates
        self.path_points = path_points

    # ---- lane/candidate-path logic: verbatim ports of nuplan_preprocessor.py's methods,
    # sourced from a live map_api instead of scenario.map_api -- no other change needed,
    # since the offline versions already only ever used current-step (t9) info. ----

    def _get_lane_or_connector(self, pt, map_api):
        lanes = map_api.get_all_map_objects(pt, SemanticMapLayer.LANE)
        if lanes:
            return lanes[0]
        connectors = map_api.get_all_map_objects(pt, SemanticMapLayer.LANE_CONNECTOR)
        if connectors:
            return connectors[0]
        return None

    def _walk_lane_branches(self, start_lane, max_candidates, horizon_m, max_hops):
        results = []
        queue = [(start_lane, [], 0.0, 0)]
        while queue and len(results) < max_candidates:
            lane, coords, length, hops = queue.pop(0)
            seg = list(lane.baseline_path.linestring.coords)
            new_coords = coords + seg
            new_length = length + lane.baseline_path.length
            outgoing = lane.outgoing_edges
            if not outgoing or new_length >= horizon_m or hops >= max_hops:
                results.append(new_coords)
                continue
            for nxt in outgoing:
                queue.append((nxt, new_coords, new_length, hops + 1))
        return results[:max_candidates]

    def _get_candidate_paths(self, pt9, origin_global, rot, ego_t9_local, map_api,
                              max_candidates=None, path_points=None, horizon_m=45.0, max_hops=3):
        max_candidates = max_candidates or self.max_candidates
        path_points = path_points or self.path_points
        candidate_paths = torch.zeros(max_candidates, path_points, 2)
        candidate_mask = torch.zeros(max_candidates, dtype=torch.bool)

        start_lane = self._get_lane_or_connector(pt9, map_api)
        raw_paths = []
        if start_lane is not None:
            raw_paths.extend(self._walk_lane_branches(start_lane, max_candidates, horizon_m, max_hops))
            for neighbor in start_lane.adjacent_edges:
                if neighbor is not None and len(raw_paths) < max_candidates:
                    raw_paths.extend(self._walk_lane_branches(neighbor, max_candidates - len(raw_paths), horizon_m, max_hops))
        raw_paths = raw_paths[:max_candidates]

        for i, coords in enumerate(raw_paths):
            if len(coords) < 2:
                continue
            line = LineString(coords)
            if line.length <= 1e-6:
                continue
            distances = np.linspace(0.0, line.length, path_points)
            pts_global = np.array([line.interpolate(d).coords[0] for d in distances], dtype=np.float32)
            pts_global_t = torch.from_numpy(pts_global)
            pts_local = torch.matmul(pts_global_t - origin_global, rot)
            candidate_paths[i] = pts_local - ego_t9_local
            candidate_mask[i] = True

        if not candidate_mask.any():
            candidate_mask[0] = True

        return candidate_paths.unsqueeze(0), candidate_mask.unsqueeze(0)

    def _get_map_features(self, map_api, origin_global, rot, node_inds, node_pos_current):
        from itertools import product
        lane_pos, lane_vec, is_inter = [], [], []

        x, y = float(origin_global[0]), float(origin_global[1])
        center = Point2D(x, y)

        layers = [SemanticMapLayer.LANE, SemanticMapLayer.LANE_CONNECTOR, SemanticMapLayer.CROSSWALK]
        proximal_map_objects = map_api.get_proximal_map_objects(center, self.lane_clip_radius, layers)

        for layer in layers:
            for map_obj in proximal_map_objects[layer]:
                try:
                    paths = []
                    if layer == SemanticMapLayer.CROSSWALK:
                        if hasattr(map_obj, 'polygon') and map_obj.polygon is not None:
                            crosswalk_pts = [(p.x, p.y) for p in map_obj.polygon.exterior.coords]
                            if crosswalk_pts:
                                paths.append(crosswalk_pts)
                    else:
                        if hasattr(map_obj, 'left_boundary') and map_obj.left_boundary is not None:
                            paths.append([(p.x, p.y) for p in map_obj.left_boundary.discrete_path])
                        if hasattr(map_obj, 'right_boundary') and map_obj.right_boundary is not None:
                            paths.append([(p.x, p.y) for p in map_obj.right_boundary.discrete_path])

                    for path in paths:
                        if not path:
                            continue
                        pts = torch.tensor(path, dtype=torch.float32)
                        if pts.ndim != 2 or pts.shape[0] < 2:
                            continue
                        dist = torch.norm(pts - origin_global, dim=1)
                        mask = dist <= self.lane_clip_radius
                        if mask.sum() < 2:
                            continue
                        pts = torch.matmul(pts[mask] - origin_global, rot)
                        lane_pos.append(pts[:-1])
                        lane_vec.append(pts[1:] - pts[:-1])
                        is_int = int(layer == SemanticMapLayer.LANE_CONNECTOR or layer == SemanticMapLayer.CROSSWALK)
                        is_inter.append(torch.full((pts.size(0) - 1,), is_int, dtype=torch.uint8))
                except Exception:
                    continue

        if not lane_vec:
            return (torch.zeros((0, 2)), torch.zeros(0, dtype=torch.uint8), torch.zeros(0, dtype=torch.uint8),
                    torch.zeros(0, dtype=torch.uint8), torch.zeros((2, 0), dtype=torch.long), torch.zeros((0, 2)))

        lane_pos = torch.cat(lane_pos)
        lane_vec = torch.cat(lane_vec)
        is_inter = torch.cat(is_inter)
        turn = torch.zeros(len(lane_vec), dtype=torch.uint8)
        ctrl = torch.zeros(len(lane_vec), dtype=torch.uint8)

        idx = torch.LongTensor(list(product(range(len(lane_vec)), node_inds))).t()
        vec = lane_pos.repeat_interleave(len(node_inds), 0) - node_pos_current.repeat(len(lane_vec), 1)
        keep = torch.norm(vec, dim=1) < self.local_radius
        return lane_vec, is_inter, turn, ctrl, idx[:, keep], vec[keep]

    # ---- online-specific: history extraction + future synthesis ----

    def _extract_history(self, history: SimulationHistoryBuffer):
        """Returns (actor_ids, pos, heads, extents_dict, n_avail) sourced from the live
        buffer's last `historical_steps` entries (fewer near simulation start -- handled by
        left-padding via `offset` below, same padding_mask convention process_one() uses for
        agents with incomplete history, just applied to everyone when the buffer itself is
        short)."""
        ego_states = history.ego_states
        observations = history.observations
        n_avail = min(len(ego_states), self.historical_steps)
        offset = self.historical_steps - n_avail  # left-pad: real data starts at this index

        current_ego = ego_states[-1]
        extents_dict = {"ego": [current_ego.car_footprint.length, current_ego.car_footprint.width]}
        actor_ids = ["ego"]
        pos = {"ego": {}}
        heads = {"ego": {}}

        recent_ego = ego_states[-n_avail:]
        recent_obs = observations[-n_avail:]
        for local_t, (es, obs) in enumerate(zip(recent_ego, recent_obs)):
            t = offset + local_t
            pos["ego"][t] = [es.center.x, es.center.y]
            heads["ego"][t] = es.center.heading
            for tracked in obs.tracked_objects:
                if tracked.tracked_object_type not in RELEVANT_TRACKED_TYPES:
                    continue
                tok = tracked.track_token
                pos.setdefault(tok, {})[t] = [tracked.center.x, tracked.center.y]
                heads.setdefault(tok, {})[t] = tracked.center.heading
                if tok not in extents_dict:
                    extents_dict[tok] = [tracked.box.length, tracked.box.width]
                if tok not in actor_ids:
                    actor_ids.append(tok)

        return actor_ids, pos, heads, extents_dict

    def _synthesize_future(self, pos_local_hist: torch.Tensor, vel_local_hist: torch.Tensor,
                            valid_now: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """v1 placeholder for other agents' future -- constant-velocity extrapolation from
        each agent's current (last real history step) position/velocity. Ego's own future
        (row 0) is filled the same way for tensor-shape uniformity but is NEVER read by
        anything on this inference path (collision_and_near_miss_score's other_rows always
        starts at lo+1, skipping ego). See module docstring for the curved-road caveat."""
        H = self.historical_steps
        T = self.future_steps
        last_pos = pos_local_hist[:, H - 1:H, :]   # [N,1,2]
        last_vel = vel_local_hist[:, H - 1:H, :]   # [N,1,2]
        steps_fwd = torch.arange(1, T + 1, device=pos_local_hist.device).view(1, T, 1)

        pos_future = last_pos + steps_fwd * last_vel * self.dt          # [N,T,2]
        vel_future = last_vel.expand(-1, T, -1)                          # held constant
        padding_future = (~valid_now).unsqueeze(1).expand(-1, T).clone()  # invalid stays invalid
        return pos_future, vel_future, padding_future

    def build_temporal_data(self, history: SimulationHistoryBuffer, map_api) -> TemporalData:
        H, T = self.historical_steps, self.future_steps

        current_ego = history.ego_states[-1]
        origin = torch.tensor([current_ego.center.x, current_ego.center.y], dtype=torch.float32)
        theta = current_ego.center.heading
        rot = torch.tensor([[np.cos(theta), -np.sin(theta)],
                             [np.sin(theta), np.cos(theta)]], dtype=torch.float32)

        actor_ids, pos, heads, extents_dict = self._extract_history(history)
        N0 = len(actor_ids)

        trajs = torch.zeros(N0, H, 2)
        headings_t = torch.zeros(N0, H)
        extents = torch.zeros(N0, 2)
        mask = torch.ones(N0, H, dtype=torch.bool)  # True = missing/invalid, matches process_one

        for i, k in enumerate(actor_ids):
            extents[i] = torch.tensor(extents_dict[k], dtype=torch.float32)
            for t, xy in pos[k].items():
                trajs[i, t] = torch.tensor(xy, dtype=torch.float32)
                headings_t[i, t] = heads[k][t]
                mask[i, t] = False

        vel_global = torch.zeros_like(trajs)
        vel_global[:, 1:] = (trajs[:, 1:] - trajs[:, :-1]) / self.dt
        vel_global[:, 0] = vel_global[:, 1]
        acc_global = torch.zeros_like(vel_global)
        acc_global[:, 1:] = (vel_global[:, 1:] - vel_global[:, :-1]) / self.dt
        acc_global[:, 0] = acc_global[:, 1]
        vel_global[mask] = 0.0
        acc_global[mask] = 0.0

        pos_local = torch.matmul(trajs - origin, rot)
        vel_local = torch.matmul(vel_global, rot)
        acc_local = torch.matmul(acc_global, rot)

        dists_at_current = torch.norm(pos_local[:, H - 1], dim=-1)
        keep_dist = dists_at_current <= self.local_radius
        keep_hist = (~mask).any(1)
        keep = keep_hist & keep_dist
        keep[0] = True

        trajs, headings_t = trajs[keep], headings_t[keep]
        pos_local, vel_local, acc_local = pos_local[keep], vel_local[keep], acc_local[keep]
        extents, mask = extents[keep], mask[keep]
        N = pos_local.size(0)

        # padding_hist stays exactly `mask` (real per-timestep validity), unmodified --
        # process_one's analogous mutations (`padding[padding[:,9],10:]=True` and the
        # <2-valid-frames variant) only ever blank the FUTURE segment, never history; the
        # equivalent exclusion here is applied below via `valid_for_future`, not by
        # overwriting history validity.
        padding_hist = mask.clone()

        bos = torch.zeros(N, H, dtype=torch.bool)
        bos[:, 0] = ~padding_hist[:, 0]
        bos[:, 1:] = padding_hist[:, :H - 1] & ~padding_hist[:, 1:H]

        x = pos_local.clone()
        x[:, 1:H] = torch.where(
            (padding_hist[:, :H - 1] | padding_hist[:, 1:H]).unsqueeze(-1),
            torch.zeros_like(x[:, 1:H]),
            x[:, 1:H] - pos_local[:, :H - 1])
        x[:, 0] = 0.0

        angles = torch.zeros(N)
        for i in range(N):
            if not padding_hist[i, H - 1] and not padding_hist[i, H - 2]:
                v = pos_local[i, H - 1] - pos_local[i, H - 2]
                angles[i] = torch.atan2(v[1], v[0])

        # An agent is eligible for future synthesis only if valid at the current step AND has
        # >=2 valid history frames (mirrors process_one's combined "invalid at t9 OR <2 valid
        # frames -> blank future" condition -- a lone valid frame can't give a trustworthy
        # finite-differenced velocity to extrapolate from).
        valid_now = ~padding_hist[:, H - 1]
        enough_history = (~padding_hist).sum(1) >= 2
        valid_for_future = valid_now & enough_history
        pos_future, vel_future, padding_future = self._synthesize_future(pos_local, vel_local, valid_for_future)

        positions_full = torch.cat([pos_local, pos_future], dim=1)
        velocities_full = torch.cat([vel_local, vel_future], dim=1)
        accelerations_full = torch.zeros(N, H + T, 2)
        padding_full = torch.cat([padding_hist, padding_future], dim=1)

        valid_nodes = (~padding_hist[:, H - 1]).nonzero().squeeze(-1).tolist()
        lane_feats = self._get_map_features(map_api, origin, rot, valid_nodes, pos_local[valid_nodes, H - 1])

        if not padding_hist[0, H - 1]:
            ego_pt9_global = Point2D(float(trajs[0, H - 1, 0]), float(trajs[0, H - 1, 1]))
            ego_candidate_paths, ego_candidate_mask = self._get_candidate_paths(
                ego_pt9_global, origin, rot, pos_local[0, H - 1], map_api)
        else:
            ego_candidate_paths = torch.zeros(1, self.max_candidates, self.path_points, 2)
            ego_candidate_mask = torch.zeros(1, self.max_candidates, dtype=torch.bool)
            ego_candidate_mask[0, 0] = True

        edge_index = torch.LongTensor(list(permutations(range(N), 2))).t()
        if edge_index.numel() == 0:
            edge_index = edge_index.reshape(2, 0)

        lane_vectors, is_intersections, turn_directions, traffic_controls, lane_actor_index, lane_actor_vectors = lane_feats
        if lane_actor_index.numel() == 0:
            lane_actor_index = lane_actor_index.reshape(2, 0)
        if lane_actor_vectors.numel() == 0:
            lane_actor_vectors = lane_actor_vectors.reshape(0, 2)
        if lane_vectors.numel() == 0:
            lane_vectors = lane_vectors.reshape(0, 2)

        data = TemporalData(
            x=x,
            positions=positions_full,
            edge_index=edge_index,
            num_nodes=N,
            padding_mask=padding_full,
            bos_mask=bos,
            rotate_angles=angles,
            lane_vectors=lane_vectors,
            is_intersections=is_intersections,
            turn_directions=turn_directions,
            traffic_controls=traffic_controls,
            lane_actor_index=lane_actor_index,
            lane_actor_vectors=lane_actor_vectors,
            velocities=velocities_full,
            accelerations=accelerations_full,
            extents=extents,
            ego_candidate_paths=ego_candidate_paths,
            ego_candidate_mask=ego_candidate_mask,
        )
        data.origin = origin.unsqueeze(0)
        data.theta = torch.tensor(theta)
        return data
