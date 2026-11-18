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
Following Section 4.1, each search phase uses 80 updates with learning rate
0.001 on continuous tasks, or 100 updates with learning rate 0.1 on discrete
tasks. The 100-update entries in Table 4 describe the discrete schedule.
Both phases use radius 0.5 and feature-range constraints in the main method.
Search uses the raw surrogate output in the sigmoid comparisons and direct
refinement objective. The final pool concatenates 128+8 records without
deduplication; StageI and Full each deliver 128 records.

Full combines pool-relative quality, support and stability with fixed fuzzy
rules, hard-pass thresholds and a 35% support pullback. The supplied
configurations explicitly set `decision.pullback` to `true`.
Support diagnosis samples at most 4,096 offline reference rows and stores this
subset with the evidence. Pullback uses that same subset and the original
selected coordinates. The candidate-range clipping with margin 0.02 is applied
after repair. Pool normalization divides by the range plus epsilon; a constant
quality pool gives Q=0, while constant distances or deviations give F=1 or S=1.
Candidate oracle evaluation starts after recommendations are frozen.

## Paper correspondence

| Paper component | Implementation |
| --- | --- |
| RankCosine, Eq. (3) | `losses/rankcosine.py` |
| Top-ρ objective, Eq. (4) | `tracer/training.py`, `kan/MultKAN.py` |
| Candidate search, Eqs. (5)-(6), (23)-(25) | `tracer/trajectory.py`, `experiments/search.py` |
| Q/F/S, Eqs. (9), (26)-(29) | `tracer/decision.py`, `tracer/fuzzy.py` |
| Fuzzy inference, Eqs. (30)-(39) | `tracer/fuzzy.py` |
| Reliability gate and hard-pass tiers, Eq. (10) | `tracer/rules.py` |
| Shared-reference support repair, Eq. (11) | `tracer/decision.py` |
| nScore50 and nScore100, Eq. (40) | `tracer/pipeline.py`, `experiments/common.py` |
| LPRA and Spearman, Eq. (41) | `experiments/metrics.py` |
| Gradient stability, Eq. (42) | `experiments/metrics.py`, `experiments/e2_regularizers.py` |

## Experiments

The E1-E5 runners default to eight seeds. E1-E4 use seeds 1-8 and E5 uses
seeds 0-7. Use `--seeds` to request a specific subset.

```bash
python -m experiments --experiment E1 --tasks ant superconductor tfbind8 --out outputs/view_noise
python -m experiments --experiment E2 --tasks ant tfbind8 --out outputs/regularizers
python -m experiments --experiment E2 --tasks ant superconductor tfbind8 --methods none top_rho --out outputs/gradient_stability
python -m experiments --experiment E3 --tasks ant superconductor tfbind8 --out outputs/reliability
python -m experiments --experiment E4 --methods tracer --out outputs/designbench
python -m experiments --experiment E5 --out outputs/soo
```

As specified in Appendix C.2, the TF-Bind-8 ablation runs in E1-E3 use radius
3 in the context phase and unconstrained refinement. E4 and the standalone
Design-Bench configurations use the main-method constraints. The effective
configuration records this choice as `search.unconstrained_refinement`.

E1 measures cross-group order preservation between both views of the original
Top-ρ group and both views of the remaining designs. Gaussian view noise is
applied without projection, as in training; discrete views are decoded before
oracle evaluation. Top-ρ anchor retention is exported as a separate diagnostic.
E2 counts all neighborhood pairs for LPRA, with ties treated as non-reversals,
and uses average ranks for Spearman correlation. It also reports gradient
directional and magnitude stability at noise scales 0.01, 0.03 and 0.05 using
eight perturbations per anchor by default. Both final nScore percentiles are
computed from the delivered 128 records.

## Outputs

Each run saves its effective configuration and source/data hashes in
`manifest.json`, training history in `training.csv`, the selected model in
`model.pt`, search pools and recommendations in `recommendations.pt`, decoded
final designs in `designs.npz`, and evaluation summaries in `results.json`.
Existing outputs are reused only when their configuration, source and data
identities match.



