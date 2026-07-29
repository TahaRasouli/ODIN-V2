#!/usr/bin/env python3
"""Launches nuBoard (nuPlan's interactive simulation visualizer) pointed at an existing
closed-loop run's .nuboard file. This is a live Bokeh web server -- it blocks/keeps running
until killed, and must be reached via SSH port-forwarding from a remote machine (see the
printed instructions on startup).

Usage:
    python launch_nuboard.py --data_root ... --map_root ... --nuboard_file <path/to/*.nuboard> \
        [--port 5006]
"""
import argparse
import os
import sys

import hydra
from hydra.utils import instantiate
from omegaconf import OmegaConf

_ODIN_V2_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ODIN_V2_ROOT not in sys.path:
    sys.path.insert(0, _ODIN_V2_ROOT)

import nuplan.planning.script  # noqa: E402
from nuplan.planning.nuboard.nuboard import NuBoard  # noqa: E402
from nuplan.planning.script.builders.scenario_building_builder import build_scenario_builder  # noqa: E402


def build_cfg(args):
    config_dir = os.path.join(os.path.dirname(nuplan.planning.script.__file__), "config", "nuboard")
    overrides = [
        f"scenario_builder.data_root={args.data_root}",
        f"scenario_builder.map_root={args.map_root}",
        f"scenario_builder.sensor_root={args.data_root}",
        # same convention-matching override as run_closed_loop_eval.py -- keeps the
        # scenario_builder consistent between the run that produced these logs and the
        # one nuBoard uses to re-render scenario/map context for them.
        "scenario_builder.scenario_mapping.subsample_ratio_override=1.0",
        f"port_number={args.port}",
    ]
    with hydra.initialize_config_dir(config_dir=config_dir):
        cfg = hydra.compose(config_name="default_nuboard", overrides=overrides)

    OmegaConf.set_struct(cfg, False)
    cfg.simulation_path = list(args.nuboard_file)
    db_files = None
    if args.db_files_glob:
        import glob
        db_files = sorted(glob.glob(args.db_files_glob, recursive=True))
        cfg.scenario_builder.db_files = db_files
    OmegaConf.set_struct(cfg, True)
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--map_root", required=True)
    ap.add_argument("--nuboard_file", required=True, action="append",
                     help="path to a .nuboard file from a completed run -- pass multiple "
                          "times to load several runs side-by-side (e.g. compare planners)")
    ap.add_argument("--port", type=int, default=5006)
    ap.add_argument("--db_files_glob", default=None,
                     help="optional explicit recursive glob for .db files, e.g. '/path/**/*.db' -- "
                          "use if the default shallow scenario_builder scan finds nothing "
                          "(same issue run_closed_loop_eval.py hit)")
    args = ap.parse_args()

    if args.db_files_glob is None:
        # default to the same recursive discovery run_closed_loop_eval.py needed, using
        # data_root itself as the glob root
        args.db_files_glob = os.path.join(args.data_root, "**", "*.db")

    cfg = build_cfg(args)

    print(f"\n{'=' * 70}")
    print(f"nuBoard starting on port {cfg.port_number}.")
    print(f"From your LOCAL machine, forward the port over SSH, e.g.:")
    print(f"  ssh -L {cfg.port_number}:localhost:{cfg.port_number} <user>@<this-server>")
    print(f"Then open http://localhost:{cfg.port_number} in your browser.")
    print(f"{'=' * 70}\n")

    scenario_builder = build_scenario_builder(cfg)
    vehicle_parameters = instantiate(cfg.scenario_builder.vehicle_parameters)

    nuboard = NuBoard(
        nuboard_paths=cfg.simulation_path,
        scenario_builder=scenario_builder,
        vehicle_parameters=vehicle_parameters,
        port_number=cfg.port_number,
        resource_prefix=cfg.resource_prefix,
        async_scenario_rendering=cfg.async_scenario_rendering,
        scenario_rendering_frame_rate_cap_hz=cfg.scenario_rendering_frame_rate_cap_hz,
    )
    nuboard.run()


if __name__ == "__main__":
    main()
