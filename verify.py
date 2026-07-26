#!/usr/bin/env python3
"""
Sandbox script to sanity-check processed NuPlan HiVT .pt files.

Usage:
    python validate_processed.py --dir /path/to/mini_processed
    python validate_processed.py --dir /path/to/mini_processed --n 20 --verbose
    python validate_processed.py --dir /path/to/mini_processed --plot sample.png

It loads a sample of files and checks:
  - the object loads and is a TemporalData
  - all expected fields exist
  - tensor shapes are mutually consistent (N, T, history/future split)
  - no NaN / Inf in float tensors
  - masks are boolean and internally consistent
  - value ranges are plausible (local coords within radius, headings, maneuver labels)
  - ego (index 0) is always present in the history
Prints a per-file report plus an aggregate summary.
"""

import os
import glob
import argparse
import math
from collections import Counter, defaultdict

import torch
import numpy as np

# Make sure TemporalData is importable (same as the preprocessor)
try:
    from utils import TemporalData  # noqa: F401
except Exception:
    TemporalData = None  # we can still inspect attributes generically


HISTORY_STEPS = 10
FUTURE_STEPS = 20
TOTAL_STEPS = 30
LOCAL_RADIUS = 30.0

EXPECTED_FIELDS = [
    "x", "y", "positions", "edge_index", "num_nodes", "padding_mask",
    "bos_mask", "rotate_angles", "lane_vectors", "is_intersections",
    "turn_directions", "traffic_controls", "lane_actor_index",
    "lane_actor_vectors", "seq_id", "av_index", "agent_index", "city",
    "origin", "theta", "ego_speed", "velocities", "accelerations",
    "extents", "maneuver_labels", "ego_candidate_paths", "ego_candidate_mask",
]

EGO_MAX_CANDIDATES = 6
EGO_PATH_POINTS = 10


class Report:
    def __init__(self, path):
        self.path = path
        self.errors = []
        self.warnings = []

    def err(self, msg):
        self.errors.append(msg)

    def warn(self, msg):
        self.warnings.append(msg)

    @property
    def ok(self):
        return len(self.errors) == 0


def _get(data, name):
    """Fetch attribute from TemporalData or dict-like object."""
    if hasattr(data, name):
        return getattr(data, name)
    try:
        return data[name]
    except Exception:
        return None


def _is_finite(t):
    if not torch.is_tensor(t):
        return True
    if not torch.is_floating_point(t):
        return True
    return bool(torch.isfinite(t).all())


def check_file(path, radius=LOCAL_RADIUS):
    rep = Report(path)
    try:
        data = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as e:
        rep.err(f"failed to load: {e}")
        return rep, None

    # --- presence of fields ---
    present = {}
    for f in EXPECTED_FIELDS:
        v = _get(data, f)
        present[f] = v
        if v is None:
            rep.err(f"missing field: {f}")

    x = present.get("x")
    y = present.get("y")
    positions = present.get("positions")
    padding = present.get("padding_mask")
    bos = present.get("bos_mask")

    # --- core shapes ---
    N = None
    if torch.is_tensor(x):
        if x.ndim != 3 or x.shape[1] != HISTORY_STEPS or x.shape[2] != 2:
            rep.err(f"x has shape {tuple(x.shape)}, expected (N,{HISTORY_STEPS},2)")
        else:
            N = x.shape[0]

    if torch.is_tensor(y):
        if y.ndim != 3 or y.shape[1] != FUTURE_STEPS or y.shape[2] != 2:
            rep.err(f"y has shape {tuple(y.shape)}, expected (N,{FUTURE_STEPS},2)")
        elif N is not None and y.shape[0] != N:
            rep.err(f"y N={y.shape[0]} != x N={N}")

    if torch.is_tensor(positions):
        if positions.ndim != 3 or positions.shape[1] != TOTAL_STEPS or positions.shape[2] != 2:
            rep.err(f"positions shape {tuple(positions.shape)}, expected (N,{TOTAL_STEPS},2)")

    num_nodes = present.get("num_nodes")
    if num_nodes is not None and N is not None and int(num_nodes) != N:
        rep.err(f"num_nodes={int(num_nodes)} != N={N}")

    # --- per-node tensors match N ---
    def check_n(name, expect_dims=None):
        t = present.get(name)
        if torch.is_tensor(t) and N is not None:
            if t.shape[0] != N:
                rep.err(f"{name} first dim {t.shape[0]} != N={N}")
            if expect_dims is not None and t.ndim != expect_dims:
                rep.err(f"{name} ndim {t.ndim} != {expect_dims}")

    check_n("padding_mask")
    check_n("bos_mask")
    check_n("rotate_angles")
    check_n("velocities")
    check_n("accelerations")
    check_n("extents")
    check_n("maneuver_labels")

    # --- masks are boolean ---
    for m_name in ("padding_mask", "bos_mask"):
        m = present.get(m_name)
        if torch.is_tensor(m) and m.dtype != torch.bool:
            rep.warn(f"{m_name} dtype is {m.dtype}, expected bool")

    # --- NaN / Inf checks ---
    for f in ("x", "y", "positions", "velocities", "accelerations",
              "extents", "lane_vectors", "lane_actor_vectors",
              "rotate_angles", "origin", "theta", "ego_speed"):
        t = present.get(f)
        if torch.is_tensor(t) and not _is_finite(t):
            rep.err(f"{f} contains NaN/Inf")

    # --- ego present through history ---
    if torch.is_tensor(padding):
        if padding.shape == (N, TOTAL_STEPS) if N else False:
            pass
        if N is not None and padding.numel() > 0:
            # ego is index 0; must have a valid current step (t=9)
            if bool(padding[0, HISTORY_STEPS - 1]):
                rep.err("ego (idx 0) is padded at current step t=9")
            # padding consistency: a fully-history-padded agent should be dropped
            hist_valid = (~padding[:, :HISTORY_STEPS]).sum(1)
            if int((hist_valid == 0).sum()) > 0:
                rep.warn(f"{int((hist_valid==0).sum())} nodes have zero valid history steps")

    # --- bos consistency: bos only where a track begins ---
    if torch.is_tensor(bos) and torch.is_tensor(padding) and N:
        # bos[:,0] should equal ~padding[:,0]
        if not torch.equal(bos[:, 0], ~padding[:, 0]):
            rep.warn("bos_mask[:,0] != ~padding_mask[:,0]")

    # --- coordinate ranges (local frame): current-step positions within radius ---
    if torch.is_tensor(positions) and positions.numel() > 0 and N:
        cur = positions[:, HISTORY_STEPS - 1]
        d = torch.norm(cur, dim=-1)
        # allow small slack for numerical error
        over = int((d > radius + 1e-3).sum())
        if over > 0:
            rep.warn(f"{over} nodes beyond local_radius at current step (max {float(d.max()):.2f}m)")
        # ego at origin-ish in local frame at t=9
        ego_d = float(torch.norm(positions[0, HISTORY_STEPS - 1]))
        if ego_d > 1.0:
            rep.warn(f"ego not near local origin at t=9 (dist {ego_d:.2f}m)")

    # --- headings / rotate_angles in [-pi, pi] ---
    ra = present.get("rotate_angles")
    if torch.is_tensor(ra) and ra.numel() > 0:
        if float(ra.abs().max()) > math.pi + 1e-3:
            rep.warn(f"rotate_angles out of [-pi,pi] (max abs {float(ra.abs().max()):.3f})")

    # --- maneuver labels in valid set {0..5} ---
    man = present.get("maneuver_labels")
    if torch.is_tensor(man) and man.numel() > 0:
        mn, mx = int(man.min()), int(man.max())
        if mn < 0 or mx > 5:
            rep.err(f"maneuver_labels out of range [0,5] (got [{mn},{mx}])")

    # --- extents plausible (length/width positive, not absurd) ---
    ext = present.get("extents")
    if torch.is_tensor(ext) and ext.numel() > 0:
        if float(ext.min()) <= 0:
            rep.warn(f"non-positive extent found (min {float(ext.min()):.2f})")
        if float(ext.max()) > 30:
            rep.warn(f"very large extent found (max {float(ext.max()):.2f}m)")

    # --- edge_index sane ---
    ei = present.get("edge_index")
    if torch.is_tensor(ei) and ei.numel() > 0 and N:
        if ei.ndim != 2 or ei.shape[0] != 2:
            rep.err(f"edge_index shape {tuple(ei.shape)}, expected (2,E)")
        elif int(ei.max()) >= N or int(ei.min()) < 0:
            rep.err(f"edge_index references node out of [0,{N-1}]")

    # --- ego candidate-path fields (lane-conditioned trajectory head) ---
    ecp = present.get("ego_candidate_paths")
    ecm = present.get("ego_candidate_mask")
    if torch.is_tensor(ecp):
        expect_shape = (1, EGO_MAX_CANDIDATES, EGO_PATH_POINTS, 2)
        if tuple(ecp.shape) != expect_shape:
            rep.err(f"ego_candidate_paths shape {tuple(ecp.shape)}, expected {expect_shape}")
        if not _is_finite(ecp):
            rep.err("ego_candidate_paths contains NaN/Inf")
    if torch.is_tensor(ecm):
        expect_shape = (1, EGO_MAX_CANDIDATES)
        if tuple(ecm.shape) != expect_shape:
            rep.err(f"ego_candidate_mask shape {tuple(ecm.shape)}, expected {expect_shape}")
        if ecm.dtype != torch.bool:
            rep.warn(f"ego_candidate_mask dtype is {ecm.dtype}, expected bool")
        if not bool(ecm.any()):
            rep.err("ego_candidate_mask has no valid candidate (fallback guarantee violated)")
    if torch.is_tensor(ecp) and torch.is_tensor(ecm) and ecp.shape[:2] == ecm.shape:
        # every masked-out slot should be exactly zero (the padding convention)
        invalid_slots = ecp[~ecm.unsqueeze(-1).unsqueeze(-1).expand_as(ecp)]
        if invalid_slots.numel() > 0 and float(invalid_slots.abs().max()) > 1e-5:
            rep.warn("ego_candidate_paths has non-zero values in masked-out slots")

    # --- lane feature consistency ---
    lv = present.get("lane_vectors")
    lai = present.get("lane_actor_index")
    lav = present.get("lane_actor_vectors")
    if torch.is_tensor(lv) and lv.numel() == 0:
        rep.warn("no lane_vectors (empty map features)")
    if torch.is_tensor(lai) and torch.is_tensor(lav):
        if lai.numel() > 0 and lai.shape[1] != lav.shape[0]:
            rep.err(f"lane_actor_index cols {lai.shape[1]} != lane_actor_vectors rows {lav.shape[0]}")

    # collect a few stats for aggregate summary
    stats = {
        "N": N,
        "n_lane_vec": int(lv.shape[0]) if torch.is_tensor(lv) else 0,
        "maneuvers": man.tolist() if torch.is_tensor(man) else [],
        "ego_speed": float(present["ego_speed"]) if torch.is_tensor(present.get("ego_speed")) else None,
        "city": present.get("city"),
    }
    return rep, stats


def maybe_plot(path, out_png):
    """Quick visual: plot local-frame trajectories + lane vectors for one file."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = torch.load(path, map_location="cpu", weights_only=False)
    pos = _get(data, "positions")
    padding = _get(data, "padding_mask")
    lv = _get(data, "lane_vectors")
    lav = _get(data, "lane_actor_vectors")
    lai = _get(data, "lane_actor_index")

    fig, ax = plt.subplots(figsize=(8, 8))

    # lane vectors (drawn from actor-relative offsets is messy; instead draw
    # lane_vectors as segments anchored at cumulative positions is not stored,
    # so we just scatter lane_actor_vectors tips relative to their actor)
    if torch.is_tensor(lav) and lav.numel() > 0:
        ax.scatter(lav[:, 0], lav[:, 1], s=2, c="lightgray", label="lane pts (actor-rel)")

    N = pos.shape[0]
    for i in range(N):
        valid = ~padding[i]
        p = pos[i][valid]
        if p.numel() == 0:
            continue
        color = "red" if i == 0 else "steelblue"
        ax.plot(p[:, 0], p[:, 1], "-", color=color, lw=2 if i == 0 else 1, alpha=0.9)
        # mark current step
        cur = pos[i, 9]
        ax.scatter([cur[0]], [cur[1]], color=color, s=30 if i == 0 else 12, zorder=5)

    ax.set_aspect("equal")
    ax.set_title(f"{os.path.basename(path)}  (ego=red, N={N})")
    ax.legend(loc="upper right", fontsize=8)
    fig.savefig(out_png, dpi=120, bbox_inches="tight")
    print(f"[plot] saved {out_png}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="processed dir, e.g. .../mini_processed")
    ap.add_argument("--n", type=int, default=50, help="number of files to sample")
    ap.add_argument("--radius", type=float, default=LOCAL_RADIUS)
    ap.add_argument("--verbose", action="store_true", help="print per-file OK lines too")
    ap.add_argument("--plot", default=None, help="save a trajectory plot of the first file to this PNG")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.dir, "*.pt")))
    if not files:
        print(f"[ERROR] no .pt files in {args.dir}")
        return
    print(f"[INFO] found {len(files)} files; sampling {min(args.n, len(files))}")

    sample = files[: args.n]

    n_ok = 0
    n_fail = 0
    total_warn = 0
    N_hist = []
    lane_hist = []
    maneuver_counter = Counter()
    city_counter = Counter()
    ego_speeds = []
    error_kinds = Counter()

    for path in sample:
        rep, stats = check_file(path, radius=args.radius)
        if rep.ok:
            n_ok += 1
            if args.verbose:
                w = f" ({len(rep.warnings)} warn)" if rep.warnings else ""
                print(f"  OK   {os.path.basename(path)}{w}")
        else:
            n_fail += 1
            print(f"  FAIL {os.path.basename(path)}")
            for e in rep.errors:
                print(f"        - {e}")
                error_kinds[e.split(":")[0].split("(")[0].strip()] += 1
        for w in rep.warnings:
            total_warn += 1
            if args.verbose:
                print(f"        ~ {w}")
        if stats:
            if stats["N"] is not None:
                N_hist.append(stats["N"])
            lane_hist.append(stats["n_lane_vec"])
            maneuver_counter.update(stats["maneuvers"])
            if stats["city"] is not None:
                city_counter[str(stats["city"])] += 1
            if stats["ego_speed"] is not None:
                ego_speeds.append(stats["ego_speed"])

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"  files checked : {len(sample)}")
    print(f"  passed        : {n_ok}")
    print(f"  failed        : {n_fail}")
    print(f"  warnings      : {total_warn}")
    if error_kinds:
        print("  error kinds   :")
        for k, v in error_kinds.most_common():
            print(f"       {v:4d}  {k}")
    if N_hist:
        arr = np.array(N_hist)
        print(f"  agents/scene  : min={arr.min()} mean={arr.mean():.1f} max={arr.max()}")
    if lane_hist:
        arr = np.array(lane_hist)
        print(f"  lane_vectors  : min={arr.min()} mean={arr.mean():.1f} max={arr.max()}"
              f"  (empty in {int((arr==0).sum())} files)")
    if ego_speeds:
        arr = np.array(ego_speeds)
        print(f"  ego_speed m/s : min={arr.min():.2f} mean={arr.mean():.2f} max={arr.max():.2f}")
    if maneuver_counter:
        labels = {0: "straight", 1: "left", 2: "right", 3: "lc-left",
                  4: "lc-right", 5: "unknown"}
        print("  maneuvers     :")
        tot = sum(maneuver_counter.values())
        for k in range(6):
            c = maneuver_counter.get(k, 0)
            print(f"       {k} {labels[k]:9s}: {c:6d} ({100*c/tot:.1f}%)")
    if city_counter:
        print(f"  logs/cities   : {len(city_counter)} distinct")

    if args.plot:
        maybe_plot(sample[0], args.plot)

    print()
    if n_fail == 0:
        print("[RESULT] all sampled files structurally valid ✓")
    else:
        print(f"[RESULT] {n_fail} file(s) failed — inspect above ✗")


if __name__ == "__main__":
    main()
