#!/usr/bin/env python3
"""Driver for real nuPlan closed-loop simulation with OdinPlanner driving ego, reading back
built-in collision (no_ego_at_fault_collisions) and progress (ego_progress_along_expert_route)
metrics.

Must run in the /tmp/odin-sim venv (real nuplan-devkit + our torch/PyG stack) -- see
setup_sim_env.sh. Uses run_simulation(cfg, planners=...) (nuplan/planning/script/
run_simulation.py) with a pre-built planner, so no Hydra `_target_` planner YAML is needed --
Hydra only handles scenario_filter/observation/ego_controller/metrics/callbacks.

Usage:
    python run_closed_loop_eval.py --data_root ... --map_root ... --ckpt_path ... \
        --n_scenarios 10 --output_dir /tmp/odin-sim/closed_loop_output --device cuda:0
"""
import argparse
import glob
import os
import sys

import hydra
import pandas as pd
from omegaconf import OmegaConf

_ODIN_V2_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ODIN_V2_ROOT not in sys.path:
    sys.path.insert(0, _ODIN_V2_ROOT)

import nuplan.planning.script  # noqa: E402
from nuplan.planning.script.run_simulation import run_simulation  # noqa: E402

from odin_planner import OdinPlanner  # noqa: E402


def build_cfg(args):
    # discover_log_dbs() (used when scenario_builder.db_files is left None) only does a
    # SHALLOW directory scan (Path.iterdir()), unlike nuplan_preprocessor.py's own recursive
    # glob -- our .db files live nested under data_root/cache/mini_set/, so the shallow scan
    # finds nothing ("No log files found!"). Pass db_files explicitly, found the same
    # recursive way nuplan_preprocessor.py already does.
    db_files = sorted(glob.glob(os.path.join(args.data_root, "**", "*.db"), recursive=True))
    if not db_files:
        raise RuntimeError(f"No .db files found under {args.data_root}")
    print(f"[INIT] found {len(db_files)} .db files under {args.data_root}")

    config_dir = os.path.join(os.path.dirname(nuplan.planning.script.__file__), "config", "simulation")
    overrides = [
        f"scenario_builder.data_root={args.data_root}",
        f"scenario_builder.map_root={args.map_root}",
        f"scenario_builder.sensor_root={args.data_root}",
        # Match the training data's ACTUAL sampling convention (raw 20Hz, see this
        # session's dt investigation) -- nuplan_mini.yaml's default scenario_mapping uses
        # subsample_ratio_override=0.5 (true 10Hz), which would feed the model
        # differently-spaced history than it was trained on. subsample_ratio_override=1.0
        # keeps the simulator's native cadence at the same raw 20Hz/0.05s-interval samples
        # nuplan_preprocessor.py used (mislabeled internally as dt=0.1, but consistently so
        # throughout training -- see online_featurizer.py's module docstring).
        "scenario_builder.scenario_mapping.subsample_ratio_override=1.0",
        "scenario_filter=all_scenarios",
        f"scenario_filter.limit_total_scenarios={args.n_scenarios}",
        "worker=sequential",  # avoid Ray multiprocessing for this first debug/small run
        "observation=box_observation",  # log-replay for other agents (standard non-reactive setup)
        "ego_controller=two_stage_controller",  # LQR tracker + kinematic bicycle model
        "simulation_metric=simulation_closed_loop_nonreactive_agents",  # has both collision + progress metrics
        f"group={args.output_dir}",
        "job_name=odin_closed_loop_test",
        # planner left at its default (null) -- run_simulation(cfg, planners=...) uses the
        # pre-built planner directly and never touches cfg.planner (confirmed by reading
        # build_simulations()'s source: `if pre_built_planners is None: build_planners(cfg.planner,...)
        # else: planners = pre_built_planners`).
    ]
    with hydra.initialize_config_dir(config_dir=config_dir):
        cfg = hydra.compose(config_name="default_simulation", overrides=overrides)
    OmegaConf.set_struct(cfg.scenario_builder, False)
    cfg.scenario_builder.db_files = db_files
    OmegaConf.set_struct(cfg.scenario_builder, True)
    return cfg


def read_metrics(output_dir: str, metric_dir: str = "metrics"):
    """Metric results land as one .parquet file per metric under <output_dir>/<metric_dir>/,
    written by metric_file_callback -- NOT the intermediate .pickle.temp files written
    during simulation itself (those get consolidated into these .parquet files by the time
    the run finishes, confirmed by inspecting a real output directory)."""
    files = sorted(glob.glob(os.path.join(output_dir, metric_dir, "*.parquet")))
    dfs = {}
    for f in files:
        name = os.path.splitext(os.path.basename(f))[0]
        try:
            dfs[name] = pd.read_parquet(f)
        except Exception as e:
            print(f"[WARN] failed to read {f}: {e}")
    return dfs, files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--map_root", required=True)
    ap.add_argument("--ckpt_path", required=True)
    ap.add_argument("--n_scenarios", type=int, default=10)
    ap.add_argument("--output_dir", default="/tmp/odin-sim/closed_loop_output")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--naive", action="store_true",
                     help="diagnostic mode: skip RuleBasedPlanner's scoring, just take the "
                          "first available lane candidate as-is -- isolates EgoTrajectoryHead's "
                          "raw generated trajectories from candidate-selection logic")
    args = ap.parse_args()

    cfg = build_cfg(args)
    print(f"[INIT] output_dir will resolve to: {cfg.output_dir}")

    planner = OdinPlanner(ckpt_path=args.ckpt_path, device=args.device,
                          use_rule_based_planner=not args.naive)
    print(f"[INIT] planner name: {planner.name()}")

    run_simulation(cfg, planners=planner)

    dfs, files = read_metrics(cfg.output_dir, cfg.metric_dir)
    print(f"\n[METRICS] found {len(files)} metric file(s) under {cfg.output_dir}/{cfg.metric_dir}/")

    print(f"\n==================== Collision / Progress Metrics ====================")
    for key in ("no_ego_at_fault_collisions", "ego_progress_along_expert_route"):
        df = dfs.get(key)
        if df is None:
            print(f"  [{key}] metric file not found")
            continue
        for _, row in df.iterrows():
            print(f"  [{row['scenario_name']}] {key}: score={row['metric_score']}")
            extra_cols = [c for c in df.columns if c.endswith("_stat_value")]
            for c in extra_cols:
                print(f"      {c.replace('_stat_value', '')}: {row[c]}")
    print("=" * 70)

    print(f"\n==================== All Metrics Summary ====================")
    for name, df in dfs.items():
        scores = df["metric_score"].tolist()
        print(f"  {name}: {scores}")
    print("=" * 70)


if __name__ == "__main__":
    main()
