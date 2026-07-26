#!/usr/bin/env python3
"""
Fast patch script: adds ego_candidate_paths/ego_candidate_mask to already-processed
.pt files IN PLACE, without redoing the full (expensive) preprocessing pipeline.

Everything needed except the map API is already stored in each .pt file
(origin, theta, positions[0,9]), so this only re-touches the scenario object to
get `map_api` for the lane-topology walk -- it does not re-parse trajectories,
velocities, lane_vectors, or maneuver labels, and does not alter them.

Only scenarios whose token already has a matching .pt file in --dir are processed
(matched by filename == f"{scenario.token}.pt"); everything else is skipped.

Each file is written atomically (to a temp file in the same directory, then
os.replace'd over the original) so a crash or interrupt mid-write leaves the
original file intact rather than corrupted/truncated.

Usage:
    python patch_ego_candidate_paths.py \
        --data_root /path/to/db/cache --map_root /path/to/nuplan-maps-v1.0 \
        --split mini --dir /path/to/mini_processed
"""
import os
import argparse

import torch
from tqdm import tqdm
from nuplan.common.actor_state.state_representation import Point2D

from nuplan_preprocessor import NuPlanHiVTPreprocessor


def patch_one(pre, data, scenario):
    origin = data.origin[0]
    theta = float(data.theta)
    rot = torch.tensor([[torch.cos(torch.tensor(theta)), -torch.sin(torch.tensor(theta))],
                         [torch.sin(torch.tensor(theta)), torch.cos(torch.tensor(theta))]],
                        dtype=torch.float32)
    ego_t9_local = data.positions[0, 9]

    if bool(data.padding_mask[0, 9]):
        # Defensive fallback -- in practice ego is always valid at t9 (it's how the
        # scene's own origin/theta were defined), but guard anyway.
        ego_candidate_paths = torch.zeros(1, 6, 10, 2)
        ego_candidate_mask = torch.zeros(1, 6, dtype=torch.bool)
        ego_candidate_mask[0, 0] = True
        return ego_candidate_paths, ego_candidate_mask

    # Invert pos_local = (point_global - origin) @ rot  =>  point_global = origin + pos_local @ rot^T
    pt9_global_xy = origin + ego_t9_local @ rot.T
    pt9_global = Point2D(float(pt9_global_xy[0]), float(pt9_global_xy[1]))

    return pre._get_candidate_paths(pt9_global, origin, rot, ego_t9_local, scenario.map_api)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--map_root", required=True)
    ap.add_argument("--split", choices=["mini", "train", "val"], default="mini")
    ap.add_argument("--dir", required=True, help="processed dir to patch IN PLACE")
    args = ap.parse_args()

    existing_tokens = {f[:-3] for f in os.listdir(args.dir) if f.endswith(".pt")}
    print(f"[INIT] {len(existing_tokens)} existing .pt files to patch in-place in {args.dir}")

    # Reuses NuPlanHiVTPreprocessor purely for its scenario list + _get_candidate_paths;
    # its own out_dir (throwaway) is not used.
    pre = NuPlanHiVTPreprocessor(
        data_root=args.data_root, map_root=args.map_root,
        split=args.split, out_dir=os.path.join(args.dir, "_patch_preprocessor_scratch"),
    )

    n_patched = 0
    n_already_patched = 0
    n_errors = 0
    for scenario in tqdm(pre.scenarios, desc="patching"):
        token = scenario.token
        if token not in existing_tokens:
            continue

        path = os.path.join(args.dir, f"{token}.pt")
        tmp_path = path + ".tmp"
        try:
            data = torch.load(path, map_location="cpu", weights_only=False)
            if hasattr(data, "ego_candidate_paths") and hasattr(data, "ego_candidate_mask"):
                n_already_patched += 1
                continue

            ego_candidate_paths, ego_candidate_mask = patch_one(pre, data, scenario)
            data.ego_candidate_paths = ego_candidate_paths
            data.ego_candidate_mask = ego_candidate_mask

            torch.save(data, tmp_path)
            os.replace(tmp_path, path)  # atomic on POSIX -- original stays intact if interrupted
            n_patched += 1
        except Exception as e:
            n_errors += 1
            print(f"[ERROR] {token}: {e}")
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    n_unmatched = len(existing_tokens) - n_patched - n_already_patched - n_errors
    print(f"\n[DONE] patched={n_patched} already_patched={n_already_patched} errors={n_errors} "
          f"unmatched_tokens={n_unmatched} (existing files whose scenario wasn't found "
          f"in this split's scenario list) total_existing={len(existing_tokens)}")


if __name__ == "__main__":
    main()
