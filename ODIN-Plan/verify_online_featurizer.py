#!/usr/bin/env python3
"""Strongest available correctness check for online_featurizer.py, independent of the
simulator: hand-builds a SimulationHistoryBuffer from a real scenario's iterations 0-9
(exactly what a live buffer would contain at the current step in a real simulation), runs
it through OnlineFeaturizer, and compares against NuPlanHiVTPreprocessor.process_one()'s
output for the SAME scenario -- the two should closely agree on every history-portion
field, since both are built from the same real 10 frames of ground truth.

Also confirms the dt assumption: real consecutive EgoState.time_point deltas should equal
the model's trained dt=0.1s.

Usage:
    python verify_online_featurizer.py --data_root ... --map_root ... [--n 5]
"""
import argparse
import os
import sys
from collections import deque

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer

from nuplan_preprocessor import NuPlanHiVTPreprocessor
from online_featurizer import OnlineFeaturizer

HISTORICAL_STEPS = 10

ok = True


def check(cond, msg):
    global ok
    status = "OK" if cond else "FAIL"
    if not cond:
        ok = False
    print(f"  [{status}] {msg}")


def build_hand_buffer(scenario, n=HISTORICAL_STEPS):
    ego_deque = deque(maxlen=n)
    obs_deque = deque(maxlen=n)
    for i in range(n):
        ego_deque.append(scenario.get_ego_state_at_iteration(i))
        obs_deque.append(scenario.get_tracked_objects_at_iteration(i))
    return SimulationHistoryBuffer(ego_state_buffer=ego_deque, observations_buffer=obs_deque)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--map_root", required=True)
    ap.add_argument("--n", type=int, default=5, help="number of scenarios to check")
    args = ap.parse_args()

    pre = NuPlanHiVTPreprocessor(
        data_root=args.data_root, map_root=args.map_root, split="mini",
        out_dir="/tmp/odin-sim/.cache/verify_featurizer_scratch",
    )
    featurizer = OnlineFeaturizer(historical_steps=HISTORICAL_STEPS, future_steps=20, dt=0.1)

    n_checked = 0
    for scenario in pre.scenarios:
        if n_checked >= args.n:
            break
        offline = pre.process_one(scenario)
        if offline is None:
            continue
        n_checked += 1
        print(f"\n=== scenario {n_checked}: {scenario.token} ===")

        # dt assumption check
        t0 = scenario.get_ego_state_at_iteration(0).time_point.time_s
        t1 = scenario.get_ego_state_at_iteration(1).time_point.time_s
        real_dt = t1 - t0
        check(abs(real_dt - 0.1) < 1e-3, f"real consecutive-frame dt ({real_dt:.4f}s) matches trained dt=0.1s")

        buf = build_hand_buffer(scenario, n=HISTORICAL_STEPS)
        online = featurizer.build_temporal_data(buf, scenario.map_api)

        check(online.x.shape == offline.x.shape,
              f"x shape matches: online={tuple(online.x.shape)} offline={tuple(offline.x.shape)}")
        check(torch.allclose(online.x, offline.x, atol=1e-2),
              f"x values match (max diff={float((online.x - offline.x).abs().max()):.4f})")

        check(online.positions[:, :HISTORICAL_STEPS].shape == offline.positions[:, :HISTORICAL_STEPS].shape,
              "positions history-slice shape matches")
        check(torch.allclose(online.positions[:, :HISTORICAL_STEPS], offline.positions[:, :HISTORICAL_STEPS], atol=1e-2),
              f"positions history values match (max diff="
              f"{float((online.positions[:, :HISTORICAL_STEPS] - offline.positions[:, :HISTORICAL_STEPS]).abs().max()):.4f})")

        check(torch.equal(online.padding_mask[:, :HISTORICAL_STEPS], offline.padding_mask[:, :HISTORICAL_STEPS]),
              "padding_mask history matches exactly")

        check(torch.allclose(online.rotate_angles, offline.rotate_angles, atol=1e-2),
              f"rotate_angles match (max diff={float((online.rotate_angles - offline.rotate_angles).abs().max()):.4f})")

        check(online.ego_candidate_mask.shape == offline.ego_candidate_mask.shape,
              "ego_candidate_mask shape matches")
        check(torch.equal(online.ego_candidate_mask, offline.ego_candidate_mask),
              "ego_candidate_mask matches exactly")
        if online.ego_candidate_mask.equal(offline.ego_candidate_mask):
            valid = online.ego_candidate_mask[0]
            check(torch.allclose(online.ego_candidate_paths[0, valid], offline.ego_candidate_paths[0, valid], atol=1e-1),
                  "ego_candidate_paths (valid slots) approximately match")

        check(bool(torch.isfinite(online.x).all()), "online.x finite")
        check(bool(torch.isfinite(online.positions).all()), "online.positions finite")
        check(bool(torch.isfinite(online.velocities).all()), "online.velocities finite")
        check(online.lane_actor_index.dim() == 2 and online.lane_actor_index.size(0) == 2,
              f"lane_actor_index degenerate-shape guard OK: {tuple(online.lane_actor_index.shape)}")

    print(f"\nchecked {n_checked} scenarios")
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
