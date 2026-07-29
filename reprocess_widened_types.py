#!/usr/bin/env python3
"""
Validation-scoped reprocessing script: re-runs the FULL preprocessing pipeline
(nuplan_preprocessor.py's process_one, now widened to RELEVANT_TRACKED_TYPES --
vehicles, pedestrians, bicycles, traffic cones, barriers, cz on-signs, and
generic objects, not just VEHICLE) for a subset of already-processed scenarios,
writing to a SEPARATE output directory (never overwrites --src_dir).

Unlike patch_ego_candidate_paths.py, this is not a cheap in-place patch: adding
new object types changes agent nodes/edges throughout the whole pipeline, so
each matched scenario gets a full fresh process_one() call, not an incremental
append.

Only scenarios whose token already has a matching .pt file in --src_dir are
considered (same matching convention as patch_ego_candidate_paths.py), and
processing stops after --limit successful writes -- this script exists purely
to validate the widened filter on a small sample (default 500) before deciding
whether to run it over the full existing 86,414-file set or the full mini split.

Each file is written atomically (temp file in --out_dir + os.replace) so an
interrupt mid-write can't leave a corrupted/truncated .pt file behind.

Usage:
    python reprocess_widened_types.py \
        --data_root /path/to/db/cache --map_root /path/to/nuplan-maps-v1.0 \
        --split mini --src_dir /path/to/mini_processed \
        --out_dir /path/to/mini_processed_widened_val --limit 500
"""
import os
import argparse

import torch
from tqdm import tqdm

from nuplan_preprocessor import NuPlanHiVTPreprocessor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--map_root", required=True)
    ap.add_argument("--split", choices=["mini", "train", "val"], default="mini")
    ap.add_argument("--src_dir", required=True,
                     help="existing processed dir whose tokens define which scenarios to redo")
    ap.add_argument("--out_dir", required=True,
                     help="SEPARATE output dir for this validation run (never --src_dir)")
    ap.add_argument("--limit", type=int, default=500,
                     help="stop after this many successfully processed files")
    args = ap.parse_args()

    assert os.path.abspath(args.out_dir) != os.path.abspath(args.src_dir), \
        "--out_dir must differ from --src_dir -- this is a validation run, not an in-place patch"

    existing_tokens = {f[:-3] for f in os.listdir(args.src_dir) if f.endswith(".pt")}
    print(f"[INIT] {len(existing_tokens)} existing .pt files in {args.src_dir}, "
          f"will reprocess up to {args.limit} of them into {args.out_dir}")

    pre = NuPlanHiVTPreprocessor(
        data_root=args.data_root, map_root=args.map_root,
        split=args.split, out_dir=args.out_dir,
    )

    n_done = 0
    n_skipped_existing_output = 0
    n_errors = 0
    n_unmatched = 0
    pbar = tqdm(pre.scenarios, desc="reprocessing")
    for scenario in pbar:
        if n_done >= args.limit:
            break

        token = scenario.token
        if token not in existing_tokens:
            n_unmatched += 1
            continue

        out_path = os.path.join(pre.out_dir, f"{token}.pt")
        if os.path.exists(out_path):
            n_skipped_existing_output += 1
            n_done += 1
            continue

        tmp_path = out_path + ".tmp"
        try:
            data = pre.process_one(scenario)
            if data is None:
                n_errors += 1
                print(f"[ERROR] {token}: process_one returned None", flush=True)
                continue

            torch.save(data, tmp_path)
            os.replace(tmp_path, out_path)  # atomic on POSIX
            n_done += 1
        except Exception as e:
            n_errors += 1
            print(f"[ERROR] {token}: {e}", flush=True)
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

        pbar.set_postfix(done=n_done, errors=n_errors)

    print(f"\n[DONE] processed={n_done} (of which {n_skipped_existing_output} already "
          f"present from a prior run) errors={n_errors} unmatched_tokens={n_unmatched} "
          f"out_dir={pre.out_dir}")


if __name__ == "__main__":
    main()
