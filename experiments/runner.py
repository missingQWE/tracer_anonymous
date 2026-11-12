"""Execute the declared matrix; all run artifacts go to the explicit --out directory."""

from copy import deepcopy
import json
from pathlib import Path

from filelock import FileLock
import torch

from tracer.storage import atomic_json, digest, file_hash, public_config
from .calibration import DEFAULT_STRENGTHS, locked_regularizer
from .common import delivery_metrics, freeze_choices, load_task, scientific_sources, search_pool
from .training import fit


def run(resolved, options):
    root = Path(options.out).resolve()
    root.parent.mkdir(parents=True, exist_ok=True)
    settings = dict(ram_steps=options.ram_steps, anchor_count=options.anchor_count,
                    ood_epochs=options.ood_epochs, offline_calibration=not options.skip_calibration)
    sources = scientific_sources()
    if options.demo_root is not None:
        from .demo import require_external_source
        sources.update(require_external_source(options.demo_root))
    plan = dict(jobs=[dict(job=r["job"], config=public_config(r["config"])) for r in resolved],
                settings=settings, sources=sources)
    for index, item in enumerate(resolved):
        if item["config"]["data"]["kind"] == "npz":
            plan["jobs"][index]["input_file_hash"] = file_hash(item["config"]["data"]["path"])
    identity = digest(plan)
    with FileLock(str(root)+".lock"):
        root.mkdir(exist_ok=True)
        plan_path = root / "plan.json"
        if plan_path.exists() and json.loads(plan_path.read_text(encoding="utf-8"))["identity"] != identity:
            raise ValueError("Existing run has different code or settings; choose a new --out directory")
        atomic_json(plan_path, dict(identity=identity, **plan))
        pending_soo = []
        for item in resolved:
            job, config = item["job"], item["config"]
            directory = root / "jobs" / job["id"]
            directory.mkdir(parents=True, exist_ok=True)
            task = load_task(job, config, root)
            result_path = directory / "results.json"
            if result_path.exists():
                old = json.loads(result_path.read_text(encoding="utf-8"))
                if old["plan_identity"] != identity or old["dataset_hash"] != task.dataset_hash:
                    raise ValueError("Completed job has an incompatible data or plan identity")
                continue
            if job["method"].startswith("demo_"):
                from .demo import recommend
                frozen = recommend(task, directory, job["method"])
                rows = [dict(method=job["method"], **delivery_metrics(task, frozen, directory / "DEMO"))]
            else:
                method = job["method"] if job["method"] in ("none", "l2", "dropout", "consistency", "infonce", "ram_listnet") else "top_rho"
                extra = {}
                if method in DEFAULT_STRENGTHS:
                    if options.skip_calibration:
                        extra = DEFAULT_STRENGTHS[method]
                    else:
                        calibration_job = dict(job, seed=1)
                        calibration_config = deepcopy(config)
                        calibration_config["seed"] = 1
                        calibration_task = load_task(calibration_job, calibration_config, root)
                        extra = locked_regularizer(calibration_task, method, root, sources)
                        del calibration_task
                model, model_directory, _ = fit(task, method, root, sources, extra)
                if job["experiment"] == "E5":
                    from .e5_soo import freeze
                    freeze(task, model, method, directory, ram_steps=options.ram_steps)
                    pending_soo.append(item)
                    del model, task
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    continue
                pool = search_pool(task, model, model_directory, sources)
                if job["experiment"] == "E3":
                    from .e3_reliability import CHOICES
                    frozen = freeze_choices(task, pool, CHOICES, directory)
                elif job["method"] == "ood":
                    from .e4_comparisons import ood_choice
                    frozen = ood_choice(task, pool, directory, epochs=options.ood_epochs)
                else:
                    label = "TRACER_Full" if job["experiment"] == "E4" else job["method"]
                    frozen = freeze_choices(task, pool, {label: ("qfs", True)}, directory)
                rows = []
                for label, record in frozen.items():
                    rows.append(dict(method=label, pullback_count=int(record["pullback"].sum()),
                                     **delivery_metrics(task, record["normalized"], directory / label)))
                if job["experiment"] == "E1":
                    from .e1_noise import diagnose
                    rows[0].update(diagnose(task, job["noise"], directory, options.anchor_count))
                elif job["experiment"] == "E2":
                    from .e2_regularizers import diagnose
                    rows[0].update(diagnose(task, model, directory))
                elif job["experiment"] == "E3":
                    from .e3_reliability import diagnose
                    counts = diagnose(task, pool, frozen, directory)
                    for row in rows:
                        row.update(counts.get(row["method"], {}))
                del model, pool, frozen
            atomic_json(result_path, dict(plan_identity=identity, job=job,
                        dataset_hash=task.dataset_hash, candidate_oracle_after_freeze=True, rows=rows))
            print("COMPLETE", job["id"], flush=True)
            del task
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        # The complete selected E5 matrix is frozen before any E5 trajectory oracle call.
        if pending_soo:
            from .e5_soo import evaluate
            atomic_json(root / "e5_freeze_complete.json", dict(jobs=len(pending_soo), before_oracle=True))
            for item in pending_soo:
                job = item["job"]
                directory = root / "jobs" / job["id"]
                task = load_task(job, item["config"], root)
                rows = evaluate(task, directory)
                atomic_json(directory / "results.json", dict(plan_identity=identity, job=job,
                            dataset_hash=task.dataset_hash, candidate_oracle_after_freeze=True, rows=rows))
                print("COMPLETE", job["id"], flush=True)
                del task
