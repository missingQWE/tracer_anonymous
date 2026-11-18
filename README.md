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

## Implementation settings

The default training configuration uses 10,000 ranking lists of length 1,000,
an 80/20 list split, batch size 128 and 100 epochs. Lists can share offline rows
across the split. Validation ranking loss selects the returned model.
The KAN uses hidden widths 32/16, grid 3 and spline order 2. Top-ρ uses
ρ=0.2, temperature 0.1, weight 0.1 and unprojected Gaussian view noise 0.01.

Search starts from the best 128 offline labels. Context search uses five
contexts of 12 items each, followed by refinement of eight endpoints.
This implementation applies radius and feature-range constraints in both
search phases. The final pool concatenates 128+8 records without deduplication;
StageI and Full each deliver 128 records.

Full combines pool-relative quality, support and stability with fixed fuzzy
rules, hard-pass thresholds and a 35% support pullback. The supplied
configurations explicitly set `decision.pullback` to `true`.
Diagnostic and pullback reference subsets are sampled independently when the
dataset exceeds 4,096 rows; contraction to the diagnostic subset is therefore
not guaranteed.
Candidate oracle evaluation starts after recommendations are frozen.

## Outputs

Each run saves its effective configuration and source/data hashes in
`manifest.json`, training history in `training.csv`, the selected model in
`model.pt`, search pools and recommendations in `recommendations.pt`, decoded
final designs in `designs.npz`, and evaluation summaries in `results.json`.
Existing outputs are reused only when their configuration, source and data
identities match.

## Code

```text
run.py                 command-line entry point
tracer/                data, training, search, selection and evaluation
kan/                   KAN backbone and contrastive objective
losses/                RankCosine ranking objective
configs/               benchmark and custom-data configurations
```

## Third-party attribution

`kan/` derives from [pykan](https://github.com/KindXiaoming/pykan), with local
training and differentiable-feature changes. Its MIT copyright and license
text are retained in [LICENSES/pykan-MIT.txt](LICENSES/pykan-MIT.txt).

Ranking-loss code inherits from [allRank](https://github.com/allegro/allRank),
adapted through [Offline-RaM](https://github.com/lamda-bbo/Offline-RaM), which
also informed preprocessing and search. The Apache 2.0 license is retained in
[LICENSES/allRank-Apache-2.0.txt](LICENSES/allRank-Apache-2.0.txt).

External benchmark resources remain subject to their upstream terms.
No new project-wide license grant is assigned to original contributions.
