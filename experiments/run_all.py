"""Master experiment runner. Iterates over all (dataset, method, epsilon) combinations."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

TABULAR_DATASETS = ["nsl_kdd", "unsw_nb15", "uci_har"]
VISION_DATASETS = ["cifar100"]
LLM_DATASETS = ["banking77", "clinc150", "ag_news", "headlines"]

ALL_DATASETS = TABULAR_DATASETS + VISION_DATASETS + LLM_DATASETS

ALL_METHODS = [
    "nomad",
    "role_model",
    "cost_cascade",
    "frugalgpt",
    "routellm",
    "automix",
    "c3po",
    "cascade_routing",
    "online_cascade",
]

SCRIPT_DIR = Path(__file__).parent


def parse_args():
    parser = argparse.ArgumentParser(description="Run all NOMAD experiments.")
    parser.add_argument(
        "--datasets",
        type=str,
        default="all",
        help="Comma-separated dataset names or 'all'.",
    )
    parser.add_argument(
        "--methods",
        type=str,
        default="all",
        help="Comma-separated method names or 'all'.",
    )
    parser.add_argument(
        "--epsilons",
        type=str,
        default="0.05,0.10,0.15,0.20",
        help="Comma-separated epsilon values.",
    )
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--output_dir", type=str, default="results/")
    parser.add_argument("--db_url", type=str, default=None, help="Postgres URL passed through to sub-scripts.")
    return parser.parse_args()


def get_experiment_script(dataset: str) -> str:
    """Return the experiment script path for a given dataset."""
    if dataset in TABULAR_DATASETS:
        return str(SCRIPT_DIR / "exp_tabular.py")
    elif dataset in VISION_DATASETS:
        return str(SCRIPT_DIR / "exp_vision.py")
    elif dataset in LLM_DATASETS:
        return str(SCRIPT_DIR / "exp_llm.py")
    else:
        raise ValueError(f"Unknown dataset: {dataset}")


def main():
    args = parse_args()

    # Initialize DB once at startup if configured
    if args.db_url:
        os.environ["DATABASE_URL"] = args.db_url
    if os.environ.get("DATABASE_URL"):
        from db.connection import init_db
        init_db()

    datasets = ALL_DATASETS if args.datasets == "all" else args.datasets.split(",")
    methods = ALL_METHODS if args.methods == "all" else args.methods.split(",")
    epsilons = [float(e) for e in args.epsilons.split(",")]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results_index = []

    for dataset in datasets:
        script = get_experiment_script(dataset)
        for epsilon in epsilons:
            for method in methods:
                result_name = f"{dataset}_{method}_{epsilon:.2f}"
                result_path = output_dir / f"{result_name}.json"

                if result_path.exists():
                    print(f"[SKIP] {result_name} already exists.")
                    results_index.append(str(result_path))
                    continue

                print(f"[RUN] {result_name}")
                cmd = [
                    sys.executable,
                    script,
                    "--dataset", dataset,
                    "--method", method,
                    "--epsilon", str(epsilon),
                    "--n_folds", str(args.n_folds),
                    "--output_dir", str(output_dir),
                ]
                if args.db_url:
                    cmd.extend(["--db_url", args.db_url])
                try:
                    subprocess.run(cmd, check=True)
                    results_index.append(str(result_path))
                except subprocess.CalledProcessError as e:
                    print(f"[FAIL] {result_name}: {e}")

    # Write index of completed results
    index_path = output_dir / "index.json"
    with open(index_path, "w") as f:
        json.dump(results_index, f, indent=2)
    print(f"\nDone. Results index written to {index_path}")


if __name__ == "__main__":
    main()
