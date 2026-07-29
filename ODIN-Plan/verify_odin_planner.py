#!/usr/bin/env python3
"""Unit test for OdinPlanner.compute_planner_trajectory against a hand-built PlannerInput
from a real scenario -- checks it runs without exception, the returned trajectory's t=0
state matches ego's real current state exactly, and the predicted speed profile is sane
(no NaNs, no absurd jumps), before spending a real simulation run on it.

Usage:
    python verify_odin_planner.py --data_root ... --map_root ... --ckpt_path ... [--n 3]
"""
import argparse
import os
import sys
from collections import deque

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
from nuplan.planning.simulation.planner.abstract_planner import PlannerInitialization, PlannerInput
from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration

from nuplan_preprocessor import NuPlanHiVTPreprocessor
from odin_planner import OdinPlanner

HISTORICAL_STEPS = 10
FUTURE_STEPS = 20
MAX_REASONABLE_SPEED = 40.0  # m/s (~144 km/h) -- generous sanity bound, not a real limit

ok = True


def check(cond, msg):
    global ok
    status = "OK" if cond else "FAIL"
    if not cond:
        ok = False
    print(f"  [{status}] {msg}")


def build_hand_input(scenario, n=HISTORICAL_STEPS):
    ego_deque, obs_deque = deque(maxlen=n), deque(maxlen=n)
    for i in range(n):
        ego_deque.append(scenario.get_ego_state_at_iteration(i))
        obs_deque.append(scenario.get_tracked_objects_at_iteration(i))
    buf = SimulationHistoryBuffer(ego_state_buffer=ego_deque, observations_buffer=obs_deque)
    iteration = SimulationIteration(time_point=ego_deque[-1].time_point, index=n - 1)
    planner_input = PlannerInput(iteration=iteration, history=buf, traffic_light_data=None)
    return planner_input


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--map_root", required=True)
    ap.add_argument("--ckpt_path", required=True)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    pre = NuPlanHiVTPreprocessor(
        data_root=args.data_root, map_root=args.map_root, split="mini",
        out_dir="/tmp/odin-sim/.cache/verify_planner_scratch",
    )

    planner = OdinPlanner(ckpt_path=args.ckpt_path, historical_steps=HISTORICAL_STEPS,
                           future_steps=FUTURE_STEPS, device=args.device)

    n_checked = 0
    for scenario in pre.scenarios:
        if n_checked >= args.n:
            break
        if scenario.get_number_of_iterations() < HISTORICAL_STEPS:
            continue
        n_checked += 1
        print(f"\n=== scenario {n_checked}: {scenario.token} ===")

        initialization = PlannerInitialization(
            route_roadblock_ids=[], mission_goal=None, map_api=scenario.map_api)
        planner.initialize(initialization)

        planner_input = build_hand_input(scenario, n=HISTORICAL_STEPS)
        current_ego = planner_input.history.ego_states[-1]

        try:
            trajectory = planner.compute_planner_trajectory(planner_input)
            check(True, "compute_planner_trajectory ran without exception")
        except Exception as e:
            check(False, f"compute_planner_trajectory raised: {type(e).__name__}: {e}")
            continue

        states = trajectory.get_sampled_trajectory()
        check(len(states) == FUTURE_STEPS + 1, f"trajectory has {len(states)} states (expected {FUTURE_STEPS + 1})")

        t0 = states[0]
        check(abs(t0.center.x - current_ego.center.x) < 1e-6 and abs(t0.center.y - current_ego.center.y) < 1e-6,
              f"t=0 state matches current ego position exactly "
              f"(diff=({t0.center.x - current_ego.center.x:.6f}, {t0.center.y - current_ego.center.y:.6f}))")

        speeds = [float(np.linalg.norm([s.dynamic_car_state.center_velocity_2d.x,
                                         s.dynamic_car_state.center_velocity_2d.y]))
                  for s in states[1:]]

        check(all(np.isfinite(s) for s in speeds), "all predicted speeds are finite (no NaN/Inf)")
        check(all(0.0 <= s <= MAX_REASONABLE_SPEED for s in speeds),
              f"all predicted speeds in [0, {MAX_REASONABLE_SPEED}] m/s "
              f"(min={min(speeds):.2f}, max={max(speeds):.2f})")

        jumps = [abs(speeds[i + 1] - speeds[i]) for i in range(len(speeds) - 1)]
        check(max(jumps) < 20.0, f"no absurd step-to-step speed jumps (max jump={max(jumps):.2f} m/s)")

    print(f"\nchecked {n_checked} scenarios")
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
