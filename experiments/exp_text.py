"""Text classification experiments (AG News, Banking77, CLINC150, Headlines).

Uses pretrained BERT-family models, fine-tunes classifier heads, runs NOMAD + baselines.
"""

import argparse
import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from torch.utils.data import DataLoader, Dataset

from datasets.loader import load_dataset
from nomad.cascade import NomadCascade
from nomad.metrics import evaluate_cascade
from nomad.confusion import ConfusionAnalyzer

RANDOM_SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_COST_SAMPLES = 500
BATCH_SIZE = 32
FINETUNE_EPOCHS = 5
FINETUNE_LR = 2e-5
MAX_LENGTH = 128


# ---------------------------------------------------------------------------
# Text Dataset for DataLoader
# ---------------------------------------------------------------------------

class TextClassificationDataset(Dataset):
    """Wraps text arrays + labels for DataLoader."""

    def __init__(self, texts, labels, tokenizer, max_length=MAX_LENGTH):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            str(self.texts[idx]),
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
        }


# ---------------------------------------------------------------------------
# Model Wrapper
# ---------------------------------------------------------------------------

class TorchTextModelWrapper:
    """Wraps a fine-tuned HuggingFace model + tokenizer to ModelWrapper interface."""

    def __init__(self, model, tokenizer, cost_ms: float, max_length=MAX_LENGTH):
        self.model = model.eval().to(DEVICE)
        self.tokenizer = tokenizer
        self.cost = cost_ms
        self.max_length = max_length

    @torch.no_grad()
    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Predict on an array of text strings.

        Args:
            X: Array of strings, shape (N,).

        Returns:
            (predictions, probabilities) where predictions is (N,) and
            probabilities is (N, n_classes).
        """
        all_probs = []
        texts = list(X)

        for i in range(0, len(texts), BATCH_SIZE):
            batch_texts = texts[i : i + BATCH_SIZE]
            encoding = self.tokenizer(
                batch_texts,
                max_length=self.max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            input_ids = encoding["input_ids"].to(DEVICE)
            attention_mask = encoding["attention_mask"].to(DEVICE)

            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            probs = torch.softmax(outputs.logits, dim=1).cpu().numpy()
            all_probs.append(probs)

        probs = np.concatenate(all_probs, axis=0)
        preds = probs.argmax(axis=1)
        return preds, probs


# ---------------------------------------------------------------------------
# Fine-tuning
# ---------------------------------------------------------------------------

def _finetune(model, tokenizer, X_train, y_train, n_classes):
    """Fine-tune classifier head only (base frozen)."""
    from transformers import AutoModelForSequenceClassification

    model = model.to(DEVICE)
    model.train()

    # Freeze all parameters
    for param in model.parameters():
        param.requires_grad = False

    # Unfreeze classifier head
    if hasattr(model, "classifier"):
        for param in model.classifier.parameters():
            param.requires_grad = True
    elif hasattr(model, "cls"):
        for param in model.cls.parameters():
            param.requires_grad = True
    else:
        # Fallback: unfreeze last module
        last_module = list(model.children())[-1]
        for param in last_module.parameters():
            param.requires_grad = True

    dataset = TextClassificationDataset(X_train, y_train, tokenizer)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), lr=FINETUNE_LR
    )
    criterion = nn.CrossEntropyLoss()

    for epoch in range(FINETUNE_EPOCHS):
        total_loss = 0.0
        for batch in loader:
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["label"].to(DEVICE)

            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(outputs.logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"    Epoch {epoch+1}/{FINETUNE_EPOCHS}, loss={total_loss/len(loader):.4f}")

    model.eval()
    return model


# ---------------------------------------------------------------------------
# Cost measurement
# ---------------------------------------------------------------------------

def _measure_cost(model, tokenizer, texts) -> float:
    """Measure average inference cost in ms on sample texts."""
    sample = texts[:N_COST_SAMPLES]
    model.eval()

    # Warmup
    with torch.no_grad():
        enc = tokenizer(
            list(sample[:10]), max_length=MAX_LENGTH, padding="max_length",
            truncation=True, return_tensors="pt",
        )
        model(input_ids=enc["input_ids"].to(DEVICE), attention_mask=enc["attention_mask"].to(DEVICE))
    if DEVICE == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(sample), BATCH_SIZE):
            batch_texts = list(sample[i : i + BATCH_SIZE])
            enc = tokenizer(
                batch_texts, max_length=MAX_LENGTH, padding="max_length",
                truncation=True, return_tensors="pt",
            )
            model(input_ids=enc["input_ids"].to(DEVICE), attention_mask=enc["attention_mask"].to(DEVICE))
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - start) * 1000 / len(sample)
    return elapsed_ms


# ---------------------------------------------------------------------------
# Portfolio
# ---------------------------------------------------------------------------

MODEL_SPECS = [
    ("DistilBERT", "distilbert-base-uncased"),
    ("BERT-base", "bert-base-uncased"),
    ("RoBERTa-base", "roberta-base"),
    ("DeBERTa-v3-base", "microsoft/deberta-v3-base"),
]


def build_text_portfolio(X_train, y_train, n_classes):
    """Build and fine-tune BERT-family model portfolio.

    Returns list of (name, TorchTextModelWrapper) sorted by cost (cheap to expensive).
    """
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    portfolio = []
    for name, model_id in MODEL_SPECS:
        print(f"  Loading {name} ({model_id})...")
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_id, num_labels=n_classes
        )

        print(f"  Fine-tuning {name}...")
        model = _finetune(model, tokenizer, X_train, y_train, n_classes)

        cost_ms = _measure_cost(model, tokenizer, X_train)
        wrapper = TorchTextModelWrapper(model, tokenizer, cost_ms=cost_ms)
        portfolio.append((name, wrapper))
        print(f"    {name}: cost={cost_ms:.3f} ms/sample")

    portfolio.sort(key=lambda x: x[1].cost)
    return portfolio


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------

def run_experiment(dataset, method, epsilon, n_folds, output_dir, db_conn=None):
    """Run a single (dataset, method, epsilon) experiment with cross-validation."""
    print(f"\n=== {dataset} | {method} | eps={epsilon} ===")

    # DB idempotency check
    if db_conn is not None:
        from db.store import experiment_exists
        if experiment_exists(db_conn, dataset, method, epsilon):
            print(f"  [SKIP-DB] Already in database.")
            return None

    X_train, y_train, X_val, y_val, X_test, y_test, class_names = load_dataset(dataset)
    n_classes = len(class_names)

    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    from sklearn.model_selection import StratifiedKFold

    # For cross-validation, combine train+val and re-split
    X_all = np.concatenate([X_train, X_val], axis=0)
    y_all = np.concatenate([y_train, y_val], axis=0)

    fold_results = []
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_SEED)

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_all, y_all)):
        print(f"\n--- Fold {fold_idx + 1}/{n_folds} ---")
        X_tr, y_tr = X_all[train_idx], y_all[train_idx]
        X_vl, y_vl = X_all[val_idx], y_all[val_idx]

        portfolio = build_text_portfolio(X_tr, y_tr, n_classes)
        model_names = [name for name, _ in portfolio]
        models = [wrapper for _, wrapper in portfolio]
        role_model_idx = len(models) - 1  # Most expensive = best quality

        if method in ("nomad", "nomad_global", "nomad_fixed"):
            cascade = NomadCascade(
                models=models, role_model_idx=role_model_idx, epsilon=epsilon,
                safety_scope="global" if method == "nomad_global" else "per_class",
                dynamic_reorder=method != "nomad_fixed",
            )
            cascade.fit(X_vl, y_vl)
            preds, costs, _ = cascade.predict(X_test)
            metrics = evaluate_cascade(
                y_test, preds, costs,
                role_model_quality=cascade.role_model_quality,
                role_model_cost=models[role_model_idx].cost,
                epsilon=epsilon,
                n_classes=n_classes,
            )
        else:
            # Baseline
            from experiments.exp_tabular import _load_baseline
            baseline = _load_baseline(method)
            baseline.fit(X_vl, y_vl, models, role_model_idx)
            preds, costs = baseline.classify(X_test, models)

            analyzer = ConfusionAnalyzer(n_classes, epsilon)
            rm_cm = analyzer.compute_confusion_matrix(models[role_model_idx], X_vl, y_vl)
            class_counts = np.bincount(y_vl, minlength=n_classes).astype(float)
            rm_quality = analyzer.per_class_f1_weighted(rm_cm, class_counts)

            metrics = evaluate_cascade(
                y_test, preds, costs,
                role_model_quality=rm_quality,
                role_model_cost=models[role_model_idx].cost,
                epsilon=epsilon,
                n_classes=n_classes,
            )

        metrics["fold"] = fold_idx
        metrics["model_names"] = model_names
        fold_results.append(metrics)

    # Aggregate across folds
    agg = {
        "dataset": dataset,
        "method": method,
        "epsilon": epsilon,
        "n_folds": n_folds,
        "macro_f1_mean": float(np.mean([r["macro_f1"] for r in fold_results])),
        "macro_f1_std": float(np.std([r["macro_f1"] for r in fold_results])),
        "avg_cost_mean": float(np.mean([r["avg_cost"] for r in fold_results])),
        "avg_cost_std": float(np.std([r["avg_cost"] for r in fold_results])),
        "speedup_mean": float(np.mean([r["speedup"] for r in fold_results])),
        "speedup_std": float(np.std([r["speedup"] for r in fold_results])),
        "n_violations_mean": float(np.mean([r["n_violations"] for r in fold_results])),
        "folds": fold_results,
    }

    output_path = Path(output_dir) / f"{dataset}_{method}_{epsilon:.2f}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(agg, f, indent=2)
    print(f"\nResults saved to {output_path}")

    # Store to database
    if db_conn is not None:
        from db.store import store_experiment, store_fold, store_per_class_metrics
        exp_id = store_experiment(db_conn, dataset, method, epsilon)
        if exp_id is not None:
            for fr in fold_results:
                fold_id = store_fold(
                    db_conn, exp_id, fr["fold"], fr["macro_f1"], fr["avg_cost"],
                    fr["speedup"], fr["n_violations"],
                    violated_classes=fr.get("violated_classes"),
                )
                if fold_id is not None and fr.get("per_class_metrics"):
                    store_per_class_metrics(db_conn, fold_id, fr["per_class_metrics"])
            db_conn.commit()
            print(f"  Results stored to database (experiment_id={exp_id}).")

    return agg


def parse_args():
    parser = argparse.ArgumentParser(description="Run text classification experiments.")
    parser.add_argument("--dataset", type=str, default="ag_news",
                        choices=["ag_news", "banking77", "clinc150", "headlines"])
    parser.add_argument("--method", type=str, default="nomad")
    parser.add_argument("--epsilon", type=float, default=0.10)
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--output_dir", type=str, default="results/")
    parser.add_argument("--db_url", type=str, default=None,
                        help="Postgres URL (overrides DATABASE_URL env var).")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()

    global RANDOM_SEED
    RANDOM_SEED = args.seed

    db_conn = None
    if args.db_url:
        os.environ["DATABASE_URL"] = args.db_url
    if os.environ.get("DATABASE_URL"):
        from db.connection import init_db, get_connection
        init_db()
        db_conn = get_connection().__enter__()

    run_experiment(
        args.dataset, args.method, args.epsilon, args.n_folds, args.output_dir,
        db_conn=db_conn,
    )


if __name__ == "__main__":
    main()
