# When High Surrogate Scores Mislead: Pairwise Ranking Reliability for Offline Model-Based Optimization

This is our implementation of **TRACER** for the paper titled **When High Surrogate Scores Mislead: Pairwise Ranking Reliability for Offline Model-Based Optimization**.

**Abstract**: Many scientific and engineering design tasks require searching large design spaces for high-performing designs, yet costly evaluations leave only a fixed and sparsely distributed dataset. Offline model-based optimization (MBO) addresses this setting by learning surrogate models to guide candidate search. However, surrogate-guided optimization may produce misleading preferences when candidates lie beyond well-supported regions. Recent ranking-based methods improve candidate selection by learning relative candidate preferences, but a high surrogate score or rank does not indicate whether the induced pairwise ordering is reliable. Therefore, we propose TRACER, a two-stage framework for improving pairwise ranking reliability in offline MBO. Stage I expands the utility of offline labels by extracting high-value group identities from sampled lists and propagating them to perturbed views. It also employs a Kolmogorov-Arnold Network (KAN), supported by our theoretical analysis that its compact B-spline support enables local parameter updates without disrupting well-fitted distant regions. Stage II reassesses candidate comparisons after search by integrating evidence from offline support and local prediction stability. It uses a theoretically derived reliability gate to decide when evidence beyond surrogate scores is strong enough to revise an existing priority. Extensive experiments on nine datasets across two benchmarks demonstrate the strong performance of TRACER. It achieves the best mean rank on both benchmarks, compared with 19 baselines on five Design-Bench tasks and 8 baselines on four unconstrained GTOPX tasks from SOO-Bench.

## Framework

![Framework](./image/main_framework.png)

## Environment Settings

### Dependencies

```text
- python>=3.8
- torch>=1.13
- numpy>=1.22
- scipy>=1.8
- scikit-learn>=1.1
- matplotlib>=3.5
- pandas>=1.4
- sympy>=1.11
- PyYAML>=6
- tqdm>=4.64
- loguru>=0.6
- filelock>=3.8
```

Install the core dependencies from the repository root:

```bash
python -m pip install -r requirements.txt
```

Optionally install the package in editable mode to expose the `tracer` and `tracer-experiments` CLI commands:

```bash
python -m pip install -e . --no-deps
```

For Design-Bench tasks, additionally install the legacy benchmark dependency (along with the corresponding TensorFlow/MuJoCo and oracle resources; a separate Python 3.8 environment may be required):

```bash
python -m pip install -r requirements-designbench.txt
```

### Files

This is the code structure of the repository. It mainly includes the following files, with corresponding explanations of their functionalities:

- `configs` # Task configuration JSON files for SOO-Bench, Design-Bench, and custom offline NPZ datasets.
  - `soo_gtopx2.json` # Default configuration for SOO-Bench GTOPX2.
  - `designbench_ant.json` # Configuration for Ant Morphology.
  - `designbench_dkitty.json` # Configuration for D'Kitty Morphology.
  - `designbench_superconductor.json` # Configuration for Superconductor.
  - `designbench_tfbind8.json` # Configuration for TF-Bind-8.
  - `designbench_tfbind10.json` # Configuration for TF-Bind-10.
  - `custom_npz.json` # Template configuration for custom offline `.npz` datasets.
- `tracer` # Core TRACER framework implementation (Stage I surrogate learning & search, Stage II reliability-aware reranking & repair).
  - `__main__.py` # CLI entry point (`python -m tracer` / `python run.py`).
  - `pipeline.py` # End-to-end offline training, search, reliability-aware selection, pullback, and evaluation pipeline.
  - `config.py` # Configuration loading, merging, and validation.
  - `benchmarks.py` # Offline dataset loaders and optional post-search evaluation adapters.
  - `data.py` # Ranking-list construction from offline labels.
  - `training.py` # KAN surrogate training with RankCosine and Top-ρ contrastive regularization.
  - `trajectory.py` # Two-stage context-guided search and refinement trajectories.
  - `decision.py` # Stage II candidate diagnosis, reliability-aware reranking, and support pullback repair.
  - `fuzzy.py` # Fuzzy membership functions and trust score computation.
  - `rules.py` # Fixed fuzzy inference rule base for diagnostic priority.
  - `anytime.py` # Anytime trajectory evaluation metrics for SOO-Bench.
  - `legacy_metrics.py` # Design-Bench evaluation and ranking utilities.
  - `storage.py` # Artifact serialization and configuration/data hashing.
  - `score_bounds.json` # Score normalization bounds for benchmark tasks.
- `kan` # Kolmogorov-Arnold Network (KAN) backbone and B-spline layer modules.
  - `MultKAN.py`, `KANLayer.py`, `Symbolic_KANLayer.py`, `spline.py`, `LBFGS.py`, `hypothesis.py`, `utils.py`
- `losses` # Listwise ranking objectives.
  - `base.py` # Base loss interface.
  - `rankcosine.py` # RankCosine listwise ranking loss used by TRACER.
  - `listnet.py` # ListNet listwise ranking loss for baseline comparisons.
- `experiments` # Portable diagnostic and ablation runners (E1–E5).
  - `__main__.py`, `runner.py`, `protocol.py`, `common.py`, `training.py`, `search.py`, `metrics.py`, `noise.py`, `regularizers.py`, `calibration.py`, `soo_trajectory.py`, `demo.py`, `demo_engine.py`
  - `e1_noise.py` # E1: Perturbation noise and cross-group order preservation analysis.
  - `e2_regularizers.py` # E2: Local pairwise ranking accuracy under different regularizers.
  - `e3_reliability.py` # E3: Stage II reliability-aware reranking and repair controls.
  - `e4_comparisons.py` # E4: OOD scoring and external DEMO comparison adapters.
  - `e5_soo.py` # E5: SOO-Bench anytime trajectory evaluation.
- `image` # Framework diagram and benchmark result tables used in this README.
  - `main_framework.png`
  - `DesignBench.png`
  - `SOOBench.png`
- `LICENSES` # Third-party license texts (`allRank-Apache-2.0.txt`, `pykan-MIT.txt`).
- `run.py` # Top-level script to launch TRACER runs.
- `requirements.txt` # Core Python dependencies.
- `requirements-designbench.txt` # Optional Design-Bench dependency.
- `pyproject.toml` # Package metadata and CLI entry points.
- `README.md` # Documentation and usage instructions for the codebase.

## Run Steps

### 1. SOO-Bench Tasks (Default)

Obtain a full [SOO-Bench checkout](https://github.com/zhuyiyi-123/SOO-Bench) with its native `gtopx.so` or `gtopx.dll`, and set `SOO_BENCH_ROOT` to that directory:

On Linux/macOS:

```bash
export SOO_BENCH_ROOT=/path/to/SOO-Bench
```

On Windows PowerShell:

```powershell
$env:SOO_BENCH_ROOT = "C:\path\to\SOO-Bench"
```

Run TRACER with the default configuration (`configs/soo_gtopx2.json`, seed 0, 80 context updates followed by 80 refinement updates):

```bash
python run.py
```

Select another supported GTOPX benchmark or inspect the effective configuration:

```bash
python run.py --benchmark 3 --out outputs/gtopx3_s0
python run.py --benchmark 4 --out outputs/gtopx4_s0
python run.py --benchmark 6 --out outputs/gtopx6_s0
python run.py --print-config
```

Use `--seed`, `--device`, and `--out` to override the defaults. Use a separate output directory for each configuration and seed.

### 2. Design-Bench Tasks

After preparing the [Design-Bench](https://github.com/brandontrabucco/design-bench) datasets and oracle weights, run any of the five provided configurations (`ant`, `dkitty`, `superconductor`, `tfbind8`, `tfbind10`):

```bash
python run.py --config configs/designbench_ant.json --seed 1 --device cuda:0 --out outputs/ant_s1
python run.py --config configs/designbench_tfbind8.json --seed 1 --device cuda:0 --out outputs/tf8_s1
```

Use `--device cpu` when running without a GPU. Datasets, native benchmark libraries, and pretrained oracle weights are not bundled in this repository.

### 3. Custom Offline Data

Provide an `.npz` file containing numeric `x` with shape `[N, d]` and `y` with shape `[N]` or `[N, 1]` (at least 128 rows and at least `training.list_length` rows). Specify `data.space` (`continuous` or `discrete`) and `data.objective` (`maximize` or `minimize`) in the config:

```bash
python run.py --config configs/custom_npz.json --data data/offline.npz --out outputs/custom
```

For post-search evaluation, set `data.oracle` to an importable callable such as `"my_oracle:evaluate"`. Without an oracle, final designs are exported with evaluation status `NOT_EVALUATED`.

### 4. Diagnostic and Ablation Experiments (E1–E5)

Inspect or run the E1–E5 experiment suites via the `experiments` module:

```bash
python -m experiments --experiment E1 --dry-run
python -m experiments --experiment E1 --out outputs/e1
```

### Outputs

Each run saves its effective configuration and source/data hashes in `manifest.json`, training history in `training.csv`, the selected model in `model.pt`, search pools and recommendations in `recommendations.pt`, decoded final designs in `designs.npz`, and evaluation summaries in `results.json`. Both a score-only Stage I control and the complete TRACER method are exported.

## Our Results

Design-Bench result:

![Design-Bench Result](./image/DesignBench.png)

SOO-Bench result:

![SOO-Bench Result](./image/SOOBench.png)

### Datasets

[Design-Bench](https://github.com/brandontrabucco/design-bench)

[SOO-Bench](https://github.com/zhuyiyi-123/SOO-Bench)

## Citation

If you find this work useful, please cite our paper:

```bibtex
@inproceedings{bu2027tracer,
    title = "When High Surrogate Scores Mislead: Pairwise Ranking Reliability for Offline Model-Based Optimization",
    author = "Bu, Chenyang and Zhang, Jie and Ling, Chenyi and Hong, Yunpeng and Wu, Xijin and He, Yi and Wu, Xindong",
    booktitle = "International Conference on Learning Representations (ICLR)",
    year = "2027",
    url = "https://github.com/missingQWE/tracer_anonymous"
}
```
