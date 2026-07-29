#!/usr/bin/env python3
import os
import glob
import argparse
import sys
import math
from itertools import permutations, product
from typing import Dict, List, Optional

import numpy as np
import torch
from tqdm import tqdm

# NuPlan imports
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_builder import NuPlanScenarioBuilder
from nuplan.planning.scenario_builder.scenario_filter import ScenarioFilter
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from nuplan.common.actor_state.state_representation import Point2D
from shapely.geometry import LineString

from utils import TemporalData

# Every tracked-object type except EGO (handled separately via scenario.get_ego_state_at_iteration) --
# anything active on the road, dynamic or static, should be visible to the model, not just vehicles.
RELEVANT_TRACKED_TYPES = {
    TrackedObjectType.VEHICLE, TrackedObjectType.PEDESTRIAN, TrackedObjectType.BICYCLE,
    TrackedObjectType.TRAFFIC_CONE, TrackedObjectType.BARRIER, TrackedObjectType.CZONE_SIGN,
    TrackedObjectType.GENERIC_OBJECT,
}

class DummyWorker:
    """A mock worker to bypass NuPlan's multiprocessing requirements."""
    def __init__(self):
        self.number_of_threads = 0

class NuPlanHiVTPreprocessor:
    def __init__(
        self,
        data_root: str,
        map_root: str,
        split: str,
        out_dir: str,
        local_radius: float = 30.0,
        lane_clip_radius: float = 30.0,
        lane_resolution: float = 1.0,
    ):
        self.data_root = data_root
        self.map_root = map_root
        self.split = split

        self.history_steps = 10
        self.future_steps = 20
        self.total_steps = 30
        self.dt = 0.1  # 10 Hz

        self.local_radius = local_radius
        self.lane_clip_radius = lane_clip_radius
        self.lane_resolution = lane_resolution

        self.out_dir = os.path.join(out_dir, f"{split}_processed")
        os.makedirs(self.out_dir, exist_ok=True)

        print(f"[INIT] Loading NuPlan split: {split}")
        
        db_files = glob.glob(os.path.join(self.data_root, "**/*.db"), recursive=True)
        if not db_files:
            print(f"[ERROR] No .db files found in {self.data_root}")
            sys.exit(1)
            
        scenario_filter = ScenarioFilter(
            scenario_types=None, scenario_tokens=None, log_names=None, map_names=None,
            num_scenarios_per_type=None, limit_total_scenarios=None, timestamp_threshold_s=None,
            ego_displacement_minimum_m=None, expand_scenarios=False, remove_invalid_goals=False, shuffle=False
        )
        
        self.builder = NuPlanScenarioBuilder(
            data_root=self.data_root,
            map_root=self.map_root,
            sensor_root=self.data_root,
            db_files=db_files,
            map_version="nuplan-maps-v1.0"
        )
        
        self.scenarios = self.builder.get_scenarios(scenario_filter, worker=DummyWorker())
        print(f"[INIT] {len(self.scenarios)} scenarios found.")

    def _get_lane_or_connector(self, pt, map_api):
        lanes = map_api.get_all_map_objects(pt, SemanticMapLayer.LANE)
        if lanes: return lanes[0]
        connectors = map_api.get_all_map_objects(pt, SemanticMapLayer.LANE_CONNECTOR)
        if connectors: return connectors[0]
        return None

    def _walk_lane_branches(self, start_lane, max_candidates, horizon_m, max_hops):
        """BFS from `start_lane` along outgoing_edges, branching at forks. Returns a list
        of raw (global-frame) coordinate-point lists, one per terminal branch."""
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
                              max_candidates=6, path_points=10, horizon_m=45.0, max_hops=3):
        """
        Enumerate ego's currently-available drivable lane paths from its t9 position
        (straight-ahead successor branches at forks, plus one candidate per adjacent
        left/right lane), resampled to `path_points` points each via arc-length
        interpolation. Stored relative to ego's own t9 position -- the SAME convention
        as `data.y` (displacement from the agent's own t9 position), NOT `data.x`'s
        frame-to-frame-delta convention.
        Returns (candidate_paths [1, max_candidates, path_points, 2],
                 candidate_mask [1, max_candidates] bool) -- one-per-scene fields,
        matching the existing origin/theta/ego_speed convention in this preprocessor.
        """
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
            # Fallback: single degenerate stationary candidate (all-zero, relative to
            # ego's own t9 position) -- guarantees every scene has >=1 valid slot.
            candidate_mask[0] = True

        return candidate_paths.unsqueeze(0), candidate_mask.unsqueeze(0)

    def _classify_maneuver(self, x9, y9, h9, x_end, y_end, h_end, map_api) -> int:
        start_lane = self._get_lane_or_connector(Point2D(x9, y9), map_api)
        end_lane = self._get_lane_or_connector(Point2D(x_end, y_end), map_api)
        
        if not start_lane or not end_lane:
            return 5
            
        start_id, end_id = start_lane.id, end_lane.id
        
        yaw_change = (h_end - h9 + math.pi) % (2 * math.pi) - math.pi
        dx, dy = x_end - x9, y_end - y9
        local_y = dx * math.sin(-h9) + dy * math.cos(-h9)
        
        if abs(yaw_change) > 0.26:
            return 1 if yaw_change > 0 else 2
            
        if start_id == end_id:
            return 0
            
        successors = [edge.id for edge in start_lane.outgoing_edges]
        for edge in start_lane.outgoing_edges:
            successors.extend([e.id for e in edge.outgoing_edges])
            
        if end_id in successors:
            return 0
            
        if local_y > 0.5: return 3
        elif local_y < -0.5: return 4
        
        return 0

    def _get_map_features(self, map_api, origin_global, rot, node_inds, node_pos_current):
        """
        Extracts lanes, lane connectors, boundaries, and additional semantic elements 
        like crosswalks within the clip radius.
        """
        lane_pos, lane_vec, is_inter = [], [], []

        x, y = float(origin_global[0]), float(origin_global[1])
        center = Point2D(x, y)
        
        # Expanded layers to include lanes, connectors, and crosswalks
        layers = [SemanticMapLayer.LANE, SemanticMapLayer.LANE_CONNECTOR, SemanticMapLayer.CROSSWALK]
        proximal_map_objects = map_api.get_proximal_map_objects(center, self.lane_clip_radius, layers)

        for layer in layers:
            for map_obj in proximal_map_objects[layer]:
                try:
                    paths = []
                    if layer == SemanticMapLayer.CROSSWALK:
                        # Crosswalks typically use polygon boundary geometries or discrete paths
                        if hasattr(map_obj, 'polygon') and map_obj.polygon is not None:
                            # Extract exterior boundary points of the crosswalk polygon
                            crosswalk_pts = [(p.x, p.y) for p in map_obj.polygon.exterior.coords]
                            if crosswalk_pts:
                                paths.append(crosswalk_pts)
                    else:
                        if hasattr(map_obj, 'left_boundary') and map_obj.left_boundary is not None:
                            paths.append([(p.x, p.y) for p in map_obj.left_boundary.discrete_path])
                        if hasattr(map_obj, 'right_boundary') and map_obj.right_boundary is not None:
                            paths.append([(p.x, p.y) for p in map_obj.right_boundary.discrete_path])

                    for path in paths:
                        if not path: continue

                        pts = torch.tensor(path, dtype=torch.float32)
                        if pts.ndim != 2 or pts.shape[0] < 2: continue
                        
                        dist = torch.norm(pts - origin_global, dim=1)
                        mask = dist <= self.lane_clip_radius
                        
                        if mask.sum() < 2: continue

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

    def process_one(self, scenario) -> Optional[TemporalData]:
        if scenario.get_number_of_iterations() < self.total_steps:
            return None

        ego_xy, ego_headings = [], []
        ego_pose_center = None
        
        for i in range(self.total_steps):
            state = scenario.get_ego_state_at_iteration(i)
            ego_xy.append([state.center.x, state.center.y])
            ego_headings.append(state.center.heading)
            if i == 9: ego_pose_center = state

        origin = torch.tensor([ego_pose_center.center.x, ego_pose_center.center.y], dtype=torch.float32)
        theta = ego_pose_center.center.heading
        rot = torch.tensor([[np.cos(theta), -np.sin(theta)],
                            [np.sin(theta),  np.cos(theta)]], dtype=torch.float32)

        actor_ids = ["ego"]
        pos = {"ego": {i: ego_xy[i] for i in range(self.total_steps)}}
        heads = {"ego": {i: ego_headings[i] for i in range(self.total_steps)}}
        
        ego_len = scenario.ego_vehicle_parameters.length
        ego_width = scenario.ego_vehicle_parameters.width
        extents_dict = {"ego": [ego_len, ego_width]}

        for t in range(self.total_steps):
            objs = scenario.get_tracked_objects_at_iteration(t).tracked_objects
            for obj in objs:
                if obj.tracked_object_type in RELEVANT_TRACKED_TYPES:
                    tok = obj.track_token
                    pos.setdefault(tok, {})[t] = [obj.center.x, obj.center.y]
                    heads.setdefault(tok, {})[t] = obj.center.heading
                    
                    if tok not in extents_dict:
                        extents_dict[tok] = [obj.box.length, obj.box.width]
                        
                    if tok not in actor_ids:
                        actor_ids.append(tok)

        N = len(actor_ids)
        trajs = torch.zeros((N, self.total_steps, 2))
        headings = torch.zeros((N, self.total_steps))
        extents = torch.zeros((N, 2))
        mask = torch.ones((N, self.total_steps), dtype=torch.bool)

        for i, k in enumerate(actor_ids):
            extents[i] = torch.tensor(extents_dict[k], dtype=torch.float32)
            for t, xy in pos[k].items():
                trajs[i, t] = torch.tensor(xy, dtype=torch.float32)
                headings[i, t] = heads[k][t]
                mask[i, t] = False

        if actor_ids[0] != "ego":
            idx = actor_ids.index("ego")
            trajs[[0, idx]] = trajs[[idx, 0]]
            headings[[0, idx]] = headings[[idx, 0]]
            extents[[0, idx]] = extents[[idx, 0]]
            mask[[0, idx]] = mask[[idx, 0]]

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

        dists_at_current = torch.norm(pos_local[:, 9], dim=-1)
        keep_dist = dists_at_current <= self.local_radius
        keep_hist = (~mask[:, :10]).any(1)
        keep = keep_hist & keep_dist
        keep[0] = True 

        trajs = trajs[keep]
        headings = headings[keep]
        pos_local = pos_local[keep]
        vel_local = vel_local[keep]
        acc_local = acc_local[keep]
        extents = extents[keep]
        mask = mask[keep]
        N = pos_local.size(0)

        padding = mask.clone()
        padding[padding[:, 9], 10:] = True
        padding[(~padding[:, :10]).sum(1) < 2, 10:] = True

        bos = torch.zeros((N, 10), dtype=torch.bool)
        bos[:, 0] = ~padding[:, 0]
        bos[:, 1:] = padding[:, :9] & ~padding[:, 1:10]

        x = pos_local.clone()
        x[:, 10:] = torch.where(
            (padding[:, 9].unsqueeze(-1) | padding[:, 10:]).unsqueeze(-1),
            torch.zeros_like(x[:, 10:]),
            x[:, 10:] - pos_local[:, 9].unsqueeze(1)
        )
        x[:, 1:10] = torch.where(
            (padding[:, :9] | padding[:, 1:10]).unsqueeze(-1),
            torch.zeros_like(x[:, 1:10]),
            x[:, 1:10] - pos_local[:, :9]
        )
        x[:, 0] = 0

        angles = torch.zeros(N)
        for i in range(N):
            if not padding[i, 9] and not padding[i, 8]:
                v = pos_local[i, 9] - pos_local[i, 8]
                angles[i] = torch.atan2(v[1], v[0])

        if not padding[0, 9] and not padding[0, 8]:
            v_ego = pos_local[0, 9] - pos_local[0, 8]
            ego_speed = torch.norm(v_ego) / self.dt
        else:
            ego_speed = torch.tensor(0.0)

        map_api = scenario.map_api
        maneuvers = torch.full((N,), 5, dtype=torch.long)
        
        for i in range(N):
            if padding[i, 9]: continue
            
            future_mask = ~padding[i, 10:]
            if not future_mask.any(): continue
                
            last_t = 10 + torch.where(future_mask)[0][-1].item()
            
            x9, y9 = trajs[i, 9]
            h9 = headings[i, 9]
            x_end, y_end = trajs[i, last_t]
            h_end = headings[i, last_t]
            
            maneuvers[i] = self._classify_maneuver(
                x9.item(), y9.item(), h9.item(), 
                x_end.item(), y_end.item(), h_end.item(), map_api
            )

        valid_nodes = (~padding[:, 9]).nonzero().squeeze(-1).tolist()
        lane_feats = self._get_map_features(map_api, origin, rot, valid_nodes, pos_local[valid_nodes, 9])

        if not padding[0, 9]:
            ego_pt9_global = Point2D(float(trajs[0, 9, 0]), float(trajs[0, 9, 1]))
            ego_candidate_paths, ego_candidate_mask = self._get_candidate_paths(
                ego_pt9_global, origin, rot, pos_local[0, 9], map_api)
        else:
            ego_candidate_paths = torch.zeros(1, 6, 10, 2)
            ego_candidate_mask = torch.zeros(1, 6, dtype=torch.bool)
            ego_candidate_mask[0, 0] = True

        seq_id = hash(scenario.token) % ((sys.maxsize + 1) * 2)

        return TemporalData(
            x=x[:, :10],
            y=x[:, 10:],
            positions=pos_local,
            edge_index=torch.LongTensor(list(permutations(range(N), 2))).t(),
            num_nodes=N,
            padding_mask=padding,
            bos_mask=bos,
            rotate_angles=angles,
            lane_vectors=lane_feats[0],
            is_intersections=lane_feats[1],
            turn_directions=lane_feats[2],
            traffic_controls=lane_feats[3],
            lane_actor_index=lane_feats[4],
            lane_actor_vectors=lane_feats[5],
            seq_id=seq_id,
            av_index=0,
            agent_index=0,
            city=scenario.log_name,
            origin=origin.unsqueeze(0),
            theta=torch.tensor(theta),
            ego_speed=ego_speed,
            velocities=vel_local,
            accelerations=acc_local,
            extents=extents,
            maneuver_labels=maneuvers,
            ego_candidate_paths=ego_candidate_paths,
            ego_candidate_mask=ego_candidate_mask,
        )

    def process_all(self):
        for scenario in tqdm(self.scenarios, desc=f"Processing {self.split}"):
            out_file = os.path.join(self.out_dir, f"{scenario.token}.pt")
            if not os.path.exists(out_file):
                data = self.process_one(scenario)
                if data is not None:
                    torch.save(data, out_file)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", required=True)
    p.add_argument("--map_root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--split", choices=["mini", "train", "val"], default="mini")
    args = p.parse_args()

    NuPlanHiVTPreprocessor(
        data_root=args.data_root,
        map_root=args.map_root,
        split=args.split,
        out_dir=args.out,
    ).process_all()

if __name__ == "__main__":
    main()