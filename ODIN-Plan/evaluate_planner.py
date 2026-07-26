#!/usr/bin/env python3
"""
Standalone evaluation entry point for the rule-based planner -- separate from train.py,
touches no existing files. Loads a CVAE checkpoint's encoder/head weights into
EgoTrajectoryModel (trajectory_model.py), runs RuleBasedPlanner (planner_model.py) over
a validation split, and reports how often the rule-based selection agrees with the
existing ground-truth-based "closest wins" selection (independently recomputed here,
not imported from models/cvae.py, since GT-argmin is training/eval-only logic this
script needs its own self-contained copy of).

Usage:
    python evaluate_planner.py --root /path/to/processed_dir --ckpt_path /path/to/cvae.ckpt \
        --val_batch_size 16 --n_batches 50 --device cuda
"""
import argparse
import os
import sys

import torch
from torch_geometric.loader import DataLoader

_ODIN_V2_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ODIN_V2_ROOT not in sys.path:
    sys.path.insert(0, _ODIN_V2_ROOT)

from datasets.nuplan_dataset import NuPlanHiVTDataset  # noqa: E402

from trajectory_model import EgoTrajectoryModel
from planner_model import RuleBasedPlanner


def gt_best_lane_idx(data, ego_rows, y_hat_lanes, historical_steps, future_steps):
    """Self-contained reimplementation of models/cvae.py's _ego_trajectory_step GT-based
    'closest wins' selection -- not imported, since that logic lives inline inside the
    CVAE class and this script must not depend on/edit models/cvae.py."""
    y_gt = torch.nan_to_num(data.y[ego_rows], nan=0.0).unsqueeze(1)
    diff = y_hat_lanes - y_gt
    err = torch.sqrt(torch.sum(diff ** 2, dim=-1) + 1e-6)

    valid_future = ~data.padding_mask[ego_rows, historical_steps:historical_steps + future_steps]
    err = err * valid_future.unsqueeze(1)
    err = err.sum(dim=-1) / (valid_future.unsqueeze(1).sum(dim=-1) + 1e-6)

    err = err.masked_fill(~data.ego_candidate_mask, float('inf'))
    _, best_idx = err.min(dim=1)
    return best_idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--ckpt_path", default=None, help="CVAE checkpoint to load weights from; "
                                                        "omit for random-init structural testing")
    ap.add_argument("--split", default="val", choices=["train", "val"])
    ap.add_argument("--val_batch_size", type=int, default=16)
    ap.add_argument("--n_batches", type=int, default=50)
    ap.add_argument("--historical_steps", type=int, default=10)
    ap.add_argument("--future_steps", type=int, default=20)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)

    dataset = NuPlanHiVTDataset(root=args.root, split=args.split)
    loader = DataLoader(dataset, batch_size=args.val_batch_size, shuffle=False, num_workers=0)

    model = EgoTrajectoryModel(historical_steps=args.historical_steps,
                                future_steps=args.future_steps).to(device)
    if args.ckpt_path:
        model.load_from_cvae_checkpoint(args.ckpt_path, map_location=device)
        print(f"[INIT] loaded weights from {args.ckpt_path}")
    else:
        print("[INIT] no --ckpt_path given, using random-init weights (structural test only)")
    model.eval()

    planner = RuleBasedPlanner(historical_steps=args.historical_steps, future_steps=args.future_steps)

    n_matches = 0
    n_total = 0
    n_batches_done = 0

    with torch.no_grad():
        for data in loader:
            if n_batches_done >= args.n_batches:
                break
            data = data.to(device)

            context, y_hat_lanes, candidate_paths_body, ego_rows = model(data)
            rule_idx, scores = planner.select(data, ego_rows, y_hat_lanes, data.ego_candidate_mask)
            gt_idx = gt_best_lane_idx(data, ego_rows, y_hat_lanes, args.historical_steps, args.future_steps)

            matches = (rule_idx == gt_idx).sum().item()
            n_matches += matches
            n_total += rule_idx.numel()
            n_batches_done += 1

            if n_batches_done % 10 == 0 or n_batches_done == 1:
                running_agreement = n_matches / max(n_total, 1)
                print(f"  batch {n_batches_done}/{args.n_batches}: "
                      f"running agreement={running_agreement:.4f} ({n_matches}/{n_total})")

    agreement = n_matches / max(n_total, 1)
    print(f"\n==================== Planner Evaluation Summary ====================")
    print(f"Batches evaluated: {n_batches_done} | Scenes evaluated: {n_total}")
    print(f"Rule-based vs GT-argmin agreement: {agreement:.4f} ({n_matches}/{n_total})")
    print(f"======================================================================\n")


if __name__ == "__main__":
    main()
