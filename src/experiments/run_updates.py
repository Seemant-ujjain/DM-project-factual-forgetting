"""Run LoRA updates from the command line (resumable).

    python -m src.experiments.run_updates --which pilot
    python -m src.experiments.run_updates --which all
    python -m src.experiments.run_updates --which U07,U08 --force

Finished updates (with summary.json) are skipped unless --force is given, so the
script can be restarted after a Colab disconnect.
"""
from __future__ import annotations

import argparse

import pandas as pd

from src.common import DATA, UPDATES, load_config
from src.experiments.lora_update import collect_results, run_one_update


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", default="pilot", help="pilot | all | comma-separated update IDs")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-adapter", action="store_true", help="do not save adapters (saves disk)")
    args = ap.parse_args()

    cfg = load_config()
    targets = pd.read_parquet(DATA / "targets.parquet")
    if "selected" in targets.columns and not targets["selected"].any():
        raise SystemExit("No target is selected yet: run notebook 05 first (it checks the targets).")
    chosen = targets[targets["selected"]] if "selected" in targets.columns else targets
    if args.which == "pilot":
        ids = chosen.loc[chosen["is_pilot"], "update_id"].tolist()
    elif args.which == "all":
        ids = chosen["update_id"].tolist()
    else:
        ids = [s.strip() for s in args.which.split(",")]
    for uid in ids:
        if (UPDATES / uid / "summary.json").exists() and not args.force:
            print(f"[{uid}] already done, skipping")
            continue
        run_one_update(uid, cfg, save_adapter=not args.no_adapter)
    labels, summaries = collect_results()
    print(summaries.to_string(index=False))


if __name__ == "__main__":
    main()
