"""Run with python -m tracer or python run.py."""

import argparse
import json
from pathlib import Path

from .config import load_config, validate


def main():
    parser = argparse.ArgumentParser(description="TRACER: offline ranking, search, evidence selection and repair")
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).resolve().parents[1] / "configs" / "soo_gtopx2.json",
                        help="JSON configuration (default: configs/soo_gtopx2.json)")
    parser.add_argument("--out", type=Path, default=Path("outputs/run"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", help="auto, cpu, cuda:0, ...")
    parser.add_argument("--data", type=Path, help="Override data.path for an NPZ configuration")
    parser.add_argument("--benchmark", type=int, choices=[2, 3, 4, 6])
    parser.add_argument("--print-config", action="store_true")
    options = parser.parse_args()
    config = load_config(options.config)
    for key in ("seed", "device"):
        if getattr(options, key) is not None:
            config[key] = getattr(options, key)
    if options.data:
        if config["data"]["kind"] != "npz":
            parser.error("--data requires an NPZ configuration")
        config["data"]["path"] = str(options.data)
    if options.benchmark is not None:
        config["data"]["benchmark"] = options.benchmark
    validate(config)
    if options.print_config:
        print(json.dumps(config, indent=2))
        return
    from .pipeline import run
    result = run(config, options.out)
    print(json.dumps({"seed": result["seed"], "optimizer_updates": result["optimizer_updates"],
                      "results": result["results"]}, indent=2))


if __name__ == "__main__":
    main()
