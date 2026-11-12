"""Experiment definitions and hyperparameters, without recorded measurements."""

from copy import deepcopy

from tracer.config import merge_config

ANT = "AntMorphology-Exact-v0"
SUP = "Superconductor-RandomForest-v0"
TF8 = "TFBind8-Exact-v0"
DKITTY = "DKittyMorphology-Exact-v0"
TF10 = "TFBind10-Exact-v0"
ALIASES = {"ant": ANT, "superconductor": SUP, "tfbind8": TF8,
           "dkitty": DKITTY, "tfbind10": TF10}
NOISES = (0., .005, .01, .03, .05, .1, .2, .3)
REGULARIZERS = ("none", "l2", "dropout", "consistency", "infonce", "top_rho")
METHODS = {"E1": ("top_rho",), "E2": REGULARIZERS, "E3": ("top_rho",),
           "E4": ("tracer", "ood", "demo_offline_prior", "demo_full"),
           "E5": ("top_rho", "ram_listnet")}
DEFAULT_TASKS = {"E1": (ANT, SUP, TF8), "E2": (ANT, TF8),
                 "E3": (ANT, SUP, TF8), "E4": (ANT, DKITTY, SUP, TF8, TF10)}


def task_name(value):
    if value in ALIASES:
        return ALIASES[value]
    if value in ALIASES.values():
        return value
    raise ValueError("Unknown task: " + value)


def job_name(job):
    task = job["task"].replace("-Exact-v0", "").replace("-RandomForest-v0", "")
    return "%s_%s_s%d_%s_noise%g" % (job["experiment"], task, job["seed"], job["method"], job["noise"])


def jobs(experiments, tasks=None, seeds=None, methods=None, noises=None, benchmarks=(2, 3, 4, 6)):
    """Build a deterministic matrix without loading a task or executing a model."""
    output = []
    for experiment in experiments:
        allowed = METHODS[experiment]
        selected_methods = tuple(m for m in (methods or allowed) if m in allowed)
        if not selected_methods:
            raise ValueError("No selected method belongs to " + experiment)
        if experiment == "E4" and methods is None:
            selected_methods = ("tracer", "ood", "demo_offline_prior")
        if experiment == "E5":
            selected_tasks = tuple("GTOPX%d" % b for b in benchmarks)
        else:
            selected_tasks = tuple(task_name(t) for t in tasks) if tasks else DEFAULT_TASKS[experiment]
        for task in selected_tasks:
            default_seeds = range(8) if experiment == "E5" else range(1, 9)
            if experiment in ("E2", "E3") and task != TF8:
                default_seeds = (1, 2, 3)
            for seed in seeds if seeds is not None else default_seeds:
                for method in selected_methods:
                    scales = (noises if noises is not None else NOISES) if experiment == "E1" else (.01,)
                    for noise in scales:
                        if seed < 0 or noise < 0:
                            raise ValueError("Seeds and Gaussian scales must be non-negative")
                        job = dict(experiment=experiment, task=task, seed=int(seed),
                                   method=method, noise=float(noise))
                        if experiment == "E5":
                            job["benchmark"] = int(task.replace("GTOPX", ""))
                        job["id"] = job_name(job)
                        output.append(job)
    if not output:
        raise ValueError("The experiment matrix is empty")
    return output


def configuration(job, base=None):
    """Resolve the scientific settings independently of output directories."""
    values = deepcopy(base or {})
    values["seed"] = job["seed"]
    values.setdefault("data", {})
    values["data"].setdefault("kind", "soo" if job["experiment"] == "E5" else "designbench")
    if values["data"].get("kind", "designbench") == "designbench":
        values["data"].update(task=job["task"], objective="maximize",
                              space="discrete" if job["task"] in (TF8, TF10) else "continuous")
    if job["experiment"] == "E5" and values["data"].get("kind") == "soo":
        values["data"].update(benchmark=job["benchmark"], objective="minimize", space="continuous",
                              low_percentile=25, high_percentile=75)
    values.setdefault("training", {})["view_noise"] = job["noise"]
    if job["experiment"] != "E5" and job["task"] in (TF8, TF10):
        defaults = dict(stage1_steps=100, stage2_steps=100, stage1_lr=.1, stage2_lr=.1,
                        radius=3. if job["task"] == TF8 else .5)
        defaults.update(values.get("search", {}))
        values["search"] = defaults
    if job["experiment"] == "E5":
        values.setdefault("evaluation", {}).update(mode="trajectory")
    return merge_config(values)
