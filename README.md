# NOMAD

Reference implementation of NOMAD (Navigating Optimal Model Application for
Data-streams), a framework for cost-optimal model cascades with provable
per-class quality guarantees on multiclass classification.

This repository contains:

- The NOMAD algorithm (offline cascade selection + online routing).
- Eleven baselines from the cascade-routing and quality-guarantee literature.
- Experiment runners for tabular, text, vision, and LLM-classification
  datasets.
- Analysis scripts that read per-experiment JSON outputs and produce the
  paper's figures and tables.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`vllm` is only needed for the LLM-classification experiments. Most baselines
run fine without GPU.

## Repository layout

```
nomad/          # Core NOMAD algorithm (cascade, confusion, safety,
                # selection, BAMDP variant, metrics)
baselines/      # 11 cascade / router baselines + role-model and
                # cheapest-model bounds
models/         # Thin wrappers around sklearn / HuggingFace / vLLM models
datasets/       # Dataset loader + config (datasets/configs/datasets.yaml)
experiments/    # Per-modality experiment runners + analysis +
                # figure generation
db/             # Optional Postgres result store; falls back to a no-op
                # connection if Postgres is not configured
tests/          # Unit + integration tests for the algorithm and baselines
```

## Datasets

Sixteen public datasets are supported across four modalities (10 balanced + 6
imbalanced). The full list and source URLs live in
[`datasets/configs/datasets.yaml`](datasets/configs/datasets.yaml). Most
datasets are pulled from HuggingFace, torchvision, sklearn, or UCI on first
use; `nsl_kdd` and `unsw_nb15` need a manual CSV download to
`datasets/data/<name>/` (see the YAML for the source URLs).

To verify the loader works:

```bash
export PYTHONPATH=$(pwd)
python -c "from datasets.loader import load_dataset; \
           print(load_dataset('banking77')[6][:5])"
```

## Running experiments

Single experiment:

```bash
export PYTHONPATH=$(pwd)
python experiments/exp_tabular.py --dataset uci_har --method nomad --epsilon 0.10
```

The runner writes `results/<dataset>_<method>_<epsilon>.json` with per-fold
per-class F1, macro-F1, cost, speedup, and violation count.

Batch over all methods and epsilons:

```bash
bash run_tabular.sh uci_har
bash run_bamdp.sh uci_har
```

Experiment runners by modality:

| Script | Datasets | GPU |
|--------|----------|-----|
| `experiments/exp_tabular.py` | UCI HAR, pendigits, letter, satimage | no |
| `experiments/exp_text.py`    | AG News                              | yes |
| `experiments/exp_vision.py`  | CIFAR-100, ImageNet, Food-101, CUB-200 | yes |
| `experiments/exp_llm.py`     | BANKING77, CLINC150, AG News, HEADLINES, MMLU, DBpedia-14 | yes (vLLM) |
| `experiments/exp_bamdp.py`   | any tabular                          | no |

Methods supported (12): `nomad`, `nomad_global`, `nomad_fixed`, `role_model`,
`cheapest_model`, `cost_cascade`, `frugalgpt`, `routellm`, `automix`, `c3po`,
`abc`, `cascade_routing`, `online_cascade`, `trust_or_escalate`, `moe`.

Epsilon-using methods: `nomad`, `cost_cascade`, `automix`, `cascade_routing`.
Other methods ignore the `--epsilon` argument.

## Producing figures and tables

Once `results/` is populated for the datasets and methods you care about:

```bash
python experiments/analysis.py
python experiments/generate_paper_figures.py
```

`analysis.py` writes LaTeX tables to `tables/` and aggregate plots to
`figures/`. `generate_paper_figures.py` writes the qualitative / ablation
figures to `figures/` (override the output directory with the
`NOMAD_FIGURES` environment variable if needed).

## Tests

```bash
export PYTHONPATH=$(pwd)
pytest -q
```

The tests use random arrays as inputs to verify the algorithm and baselines'
behaviour; they do not depend on any pre-computed experiment results.

## Conventions

- All models expose `predict(X) -> (predictions, probabilities)` and a
  `cost` attribute (mean inference time per input, in milliseconds).
- All baselines expose `fit(X_val, y_val, models, role_model_idx)` and
  `classify(X, models) -> (predictions, costs)`.
- Cost = average inference time per input, in milliseconds.
- Quality = macro-F1 score.
- Violations = classes where `method_F1 < (1 - epsilon) * role_model_F1`,
  measured on the held-out test set.
- Random seed: 42. 5-fold cross-validation throughout.
- Each non-LLM model in a portfolio is trained on an independent random
  subsample of the training data so that per-model errors are decorrelated.

## License

MIT. See [`LICENSE`](LICENSE).
