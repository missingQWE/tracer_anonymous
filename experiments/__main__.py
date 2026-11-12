"""Command-line entry point for E1--E5; dry-run needs only the Python standard library."""

import argparse
import json
from pathlib import Path

from .protocol import ALIASES, METHODS, configuration, jobs


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run portable TRACER E1--E5 experiments")
    parser.add_argument("--experiment", nargs="+", choices=list(METHODS), required=True)
    parser.add_argument("--tasks", nargs="+", help="Task aliases: " + ", ".join(ALIASES))
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--methods", nargs="+", choices=sorted({m for v in METHODS.values() for m in v}))
    parser.add_argument("--noise-levels", nargs="+", type=float)
    parser.add_argument("--benchmarks", nargs="+", type=int, choices=(2, 3, 4, 6), default=(2, 3, 4, 6))
    parser.add_argument("--config", type=Path, help="Optional core JSON configuration; supports custom NPZ data")
    parser.add_argument("--device", help="auto, cpu, cuda:0, ...")
    parser.add_argument("--out", type=Path, help="Explicit destination for newly generated run artifacts")
    parser.add_argument("--demo-root", type=Path, help="External DEMO source directory containing nets.py, my_model.py and util.py")
    parser.add_argument("--ram-steps", type=int, default=150, help="E5 RaM-ListNet update budget")
    parser.add_argument("--anchor-count", type=int, default=128, help="E1 diagnostic anchors")
    parser.add_argument("--ood-epochs", type=int, default=100)
    parser.add_argument("--skip-calibration", action="store_true", help="Use explicit E2 default strengths instead of offline pilots")
    parser.add_argument("--dry-run", action="store_true", help="Print settings without imports, training, oracle calls or file writes")
    args = parser.parse_args(argv)
    try:
        matrix = jobs(args.experiment, args.tasks, args.seeds, args.methods,
                      args.noise_levels, args.benchmarks)
        base = json.loads(args.config.read_text(encoding="utf-8")) if args.config else None
        if args.device:
            base = dict(base or {})
            base["device"] = args.device
        if args.ram_steps < 1 or args.anchor_count < 1 or args.ood_epochs < 1:
            raise ValueError("Step, anchor and epoch counts must be positive")
        resolved = [dict(job=job, config=configuration(job, base)) for job in matrix]
    except (ValueError, OSError) as error:
        parser.error(str(error))
    if args.dry_run:
        print(json.dumps(dict(jobs=resolved, count=len(resolved)), indent=2))
        return
    if args.out is None:
        parser.error("--out is required for execution; --dry-run never creates files")
    if any(j["method"].startswith("demo_") for j in matrix) and args.demo_root is None:
        parser.error("DEMO methods require --demo-root and an external compatible DEMO environment")
    from .runner import run
    run(resolved, args)


if __name__ == "__main__":
    main()
