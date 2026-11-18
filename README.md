# TRACER

Core source code for offline model-based optimization: ranking-list construction,
KAN training with RankCosine and Top-ρ contrastive learning, context-guided
search, refinement, reliability-aware selection, support pullback and evaluation.
The runner exports a score-only StageI control and the complete TRACER method.

## Installation

Use Python 3.8 or later and a suitable PyTorch installation. Run commands from
the repository root:

```bash
python -m pip install -r requirements.txt
```

Optional package installation exposes the `tracer` command:

```bash
python -m pip install -e . --no-deps
```

## Run

SOO-Bench GTOPX2 is the default dataset. Obtain a full
[SOO-Bench checkout](https://github.com/zhuyiyi-123/SOO-Bench) with its native
`gtopx.so` or `gtopx.dll`, and set `SOO_BENCH_ROOT` to that checkout.

On Linux/macOS:

```bash
export SOO_BENCH_ROOT=/path/to/SOO-Bench
```

On Windows PowerShell:

```powershell
$env:SOO_BENCH_ROOT = "C:\path\to\SOO-Bench"
```

Run with the default configuration:

```bash
python run.py
```

This loads `configs/soo_gtopx2.json`: GTOPX2, seed 0, continuous inputs,
native minimization, the 25th–75th percentile offline-data range and trajectory
evaluation. The device is selected automatically and outputs are saved to
`outputs/run`. Search uses 80 context updates followed by 80 refinement updates.

Select another supported GTOPX benchmark or inspect the effective settings:

```bash
python run.py --benchmark 3 --out outputs/gtopx3_s0
python run.py --benchmark 4 --out outputs/gtopx4_s0
python run.py --benchmark 6 --out outputs/gtopx6_s0
python run.py --print-config
```

Use `--seed`, `--device` and `--out` to override the defaults. Use a separate
output directory for each configuration and seed. Datasets and native benchmark
libraries are not bundled.

## Design-Bench tasks

Design-Bench tasks require their datasets, oracle resources and compatible
TensorFlow/MuJoCo environment in addition to the core dependencies:

```bash
python -m pip install -r requirements-designbench.txt
python run.py --config configs/designbench_ant.json --seed 1 --device cuda:0 --out outputs/ant_s1
python run.py --config configs/designbench_tfbind8.json --seed 1 --device cuda:0 --out outputs/tf8_s1
```

Configurations are provided for Ant Morphology, D'Kitty Morphology,
Superconductor, TF-Bind-8 and TF-Bind-10. Use `--device cpu` when appropriate.
See the [Design-Bench setup](https://github.com/brandontrabucco/design-bench).
Legacy benchmark resources may require a separate Python 3.8 environment.
Pretrained oracle weights are not bundled.

## Custom offline data

Provide an NPZ containing numeric `x` with shape `[N,d]` and `y` with shape
`[N]` or `[N,1]`. The data must contain at least 128 rows and at least
`training.list_length` rows. Declare `data.space` as `continuous` or `discrete`
and `data.objective` as `maximize` or `minimize`.

```bash
python run.py --config configs/custom_npz.json --data data/offline.npz --out outputs/custom
```

For evaluation, set `data.oracle` to an importable callable such as
`"my_oracle:evaluate"`. It receives decoded designs and returns one native
objective value per row. Without an oracle, designs are exported and their
evaluation status is `NOT_EVALUATED`.

## Outputs

Each run saves its effective configuration and source/data hashes in
`manifest.json`, training history in `training.csv`, the selected model in
`model.pt`, search pools and recommendations in `recommendations.pt`, decoded
final designs in `designs.npz`, and evaluation summaries in `results.json`.
Existing outputs are reused only when their configuration, source and data
identities match.



