#!/usr/bin/env python3
"""
Standalone sanity check for ODIN-Plan/candidate_scorer.py (matches this repo's existing
verify.py-style convention -- no pytest is used anywhere in this codebase).

Builds one synthetic scene (G=1) with 3 candidates:
  - candidate 0: smooth, realistic-speed progress, clear of the other agent -> best.
  - candidate 1: heads directly into a stationary other agent's position -> hard collision.
  - candidate 2: physically unrealistic speed, but in an empty direction (no collision)
    -> isolates the speed-feasibility penalty from the collision penalty.

Since ego's t9 position is [0,0] by convention (see nuplan_preprocessor.py), frame B
(candidate-relative, what y_hat_lanes would be) and scene-frame-absolute are numerically
identical here with no rotation applied -- so the same tensor can stand in for both
y_hat_lanes and cand_traj_scene_abs in this isolated test.
"""
import sys
import types

import torch

from candidate_scorer import (
    progress_score, comfort_penalty, speed_feasibility_penalty,
    collision_and_near_miss_score, score_candidates,
)

torch.manual_seed(0)

T = 5
HIST = 10
TOTAL = HIST + T  # 15

# --- candidate trajectories, [C, T, 2] ---
# Each step is a CONSTANT-velocity ramp (zero jump at t=0 from the implicit [0,0] start),
# so speed/comfort reflect the intended maneuver, not an accidental first-step spike.
cand0 = torch.tensor([[1., 0.], [2., 0.], [3., 0.], [4., 0.], [5., 0.]])           # straight ahead, 10 m/s, clear
cand1 = torch.tensor([[0.6, 1.0], [1.2, 2.0], [1.8, 3.0], [2.4, 4.0], [3.0, 5.0]])  # ramps toward obstacle at [3,5]
cand2 = torch.tensor([[50., -50.], [150., -150.], [300., -300.], [500., -500.], [700., -700.]])  # unrealistic speed
y_hat_lanes = torch.stack([cand0, cand1, cand2], dim=0).unsqueeze(0)  # [1, 3, T, 2]
cand_traj_scene_abs = y_hat_lanes.clone()  # identical here (ego t9 == origin, no rotation)
cand_mask = torch.ones(1, 3, dtype=torch.bool)

# --- fake 2-agent scene: ego (row 0) + one stationary "obstacle" agent (row 1) ---
positions = torch.zeros(2, TOTAL, 2)
positions[0, HIST - 1] = torch.tensor([0., 0.])          # ego at t9 = origin, by convention
positions[1, :] = torch.tensor([3., 5.])                  # obstacle: stationary at [3,5] for all time (cand1's endpoint)
velocities = torch.zeros(2, TOTAL, 2)                      # obstacle not moving -> zero velocity throughout
extents = torch.tensor([[4.0, 2.0], [4.0, 2.0]])            # both car-sized
padding_mask = torch.zeros(2, TOTAL, dtype=torch.bool)      # nothing padded/invalid
ptr = torch.tensor([0, 2])
ego_rows = torch.tensor([0])

data = types.SimpleNamespace(
    positions=positions, velocities=velocities, extents=extents,
    padding_mask=padding_mask, ptr=ptr,
)

print("=== Individual penalty terms ===")
progress = progress_score(y_hat_lanes)[0]
comfort = comfort_penalty(y_hat_lanes)[0]
speed_pen = speed_feasibility_penalty(y_hat_lanes)[0]
hard_pen, near_miss_pen = collision_and_near_miss_score(data, ego_rows, cand_traj_scene_abs, cand_mask, HIST, T)
hard_pen, near_miss_pen = hard_pen[0], near_miss_pen[0]

names = ["cand0 (clear)", "cand1 (collision)", "cand2 (unrealistic speed)"]
for i, name in enumerate(names):
    print(f"{name}: progress={progress[i]:.2f} comfort={comfort[i]:.4f} speed_pen={speed_pen[i]:.2f} "
          f"hard_collision={hard_pen[i]:.3f} near_miss={near_miss_pen[i]:.3f}")

ok = True

def check(cond, msg):
    global ok
    status = "OK" if cond else "FAIL"
    if not cond:
        ok = False
    print(f"[{status}] {msg}")

check(bool(hard_pen[1] > 0.0), "candidate 1 (heads into obstacle) has nonzero hard-collision penalty")
check(bool(hard_pen[0] == 0.0), "candidate 0 (clear) has zero hard-collision penalty")
check(bool(hard_pen[2] == 0.0), "candidate 2 (unrealistic speed, empty direction) has zero hard-collision penalty")
check(bool(speed_pen[2] > speed_pen[0]) and bool(speed_pen[2] > speed_pen[1]),
      "candidate 2 has by far the largest speed-feasibility penalty")
check(bool(speed_pen[0] < 1.0) and bool(speed_pen[1] < 1.0),
      "candidates 0 and 1 have near-zero speed-feasibility penalty (realistic speeds)")

print("\n=== Combined score ===")
scores = score_candidates(y_hat_lanes, cand_traj_scene_abs, cand_mask, data, ego_rows, HIST, T)[0]
for i, name in enumerate(names):
    print(f"{name}: score={scores[i]:.2f}")

check(bool(torch.isfinite(scores).all()), "all combined scores are finite")
check(int(scores.argmax()) == 0, "candidate 0 (clear, safe, reasonable speed) wins the combined score")
check(bool(scores[0] > scores[1]) and bool(scores[0] > scores[2]),
      "candidate 0 clearly beats both the colliding and the unrealistic-speed candidate")

# --- masking check ---
print("\n=== Masking check ===")
cand_mask2 = torch.tensor([[True, False, True]])
scores2 = score_candidates(y_hat_lanes, cand_traj_scene_abs, cand_mask2, data, ego_rows, HIST, T)[0]
check(bool(torch.isinf(scores2[1]) and scores2[1] < 0), "masked-out candidate 1 gets -inf score")
check(int(scores2.argmax()) != 1, "argmax never selects a masked-out candidate")

print(f"\n{'ALL CHECKS PASSED' if ok else 'SOME CHECKS FAILED'}")
sys.exit(0 if ok else 1)
