"""Vision experiments (CIFAR-100, ImageNet, Food-101, CUB-200).

Uses pretrained torchvision models, fine-tunes classifier head, runs NOMAD + baselines.
Supports two modes:
  - CIFAR-100: flattened pixel arrays (N, 3072)
  - ImageNet/Food-101/CUB-200: integer index arrays with on-the-fly image loading
"""

import argparse
import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset, Dataset
from torchvision import models as tv_models, transforms

from datasets.loader import load_dataset, get_vision_dataset
from nomad.cascade import NomadCascade
from nomad.metrics import evaluate_cascade
from nomad.confusion import ConfusionAnalyzer

RANDOM_SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_COST_SAMPLES = 500
BATCH_SIZE = 64
FINETUNE_EPOCHS = 10
FINETUNE_LR = 1e-3

# Standard ImageNet normalization
IMAGENET_NORMALIZE = transforms.Normalize(
    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
)

# Transform for 224x224 models (ImageNet, Food-101, CUB-200)
STANDARD_TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    IMAGENET_NORMALIZE,
])

# Transform for CIFAR-100 (32x32, resized to 224x224)
CIFAR_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224), antialias=True),
])


def _load_image_from_dataset(dataset_name, split, idx):
    """Load a PIL image from a cached vision dataset by index."""
    ds_cache = get_vision_dataset(dataset_name)
    ds = ds_cache[split]

    if dataset_name == "cub200":
        # HuggingFace dataset: returns dict with "image" key
        item = ds[int(idx)]
        img = item["image"]
    else:
        # torchvision dataset: returns (image, label)
        img, _ = ds[int(idx)]

    if not isinstance(img, Image.Image):
        img = Image.fromarray(img)
    return img.convert("RGB")


class TorchModelWrapper:
    """Wraps a PyTorch vision model to ModelWrapper interface."""

    def __init__(self, model: nn.Module, cost_ms: float, transform=None,
                 dataset_name=None, split="train"):
        self.model = model.eval().to(DEVICE)
        self.cost = cost_ms
        self.transform = transform
        self.dataset_name = dataset_name  # None for CIFAR-100 (uses pixel arrays)
        self.split = split

    @torch.no_grad()
    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.dataset_name is not None:
            # Index-based: load images from cached dataset
            indices = X.flatten().astype(int)
            tensors = []
            for idx in indices:
                img = _load_image_from_dataset(self.dataset_name, self.split, idx)
                tensors.append(self.transform(img))
            tensor = torch.stack(tensors).to(DEVICE)
        else:
            # CIFAR-100: X is (N, 3072) flattened pixels
            if X.ndim == 2 and X.shape[1] == 3072:
                imgs = X.reshape(-1, 32, 32, 3).transpose(0, 3, 1, 2)
            else:
                imgs = X
            tensor = torch.from_numpy(imgs.astype(np.float32)).to(DEVICE)
            if self.transform is not None:
                tensor = self.transform(tensor)

        logits = self.model(tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        preds = probs.argmax(axis=1)
        return preds, probs


def _measure_cost(model: nn.Module, input_shape=(1, 3, 224, 224)) -> float:
    """Measure average inference cost in ms."""
    model.eval()
    dummy = torch.randn(N_COST_SAMPLES, *input_shape[1:]).to(DEVICE)
    # Warmup
    with torch.no_grad():
        model(dummy[:10])
    torch.cuda.synchronize() if DEVICE == "cuda" else None

    start = time.perf_counter()
    with torch.no_grad():
        for i in range(0, N_COST_SAMPLES, BATCH_SIZE):
            batch = dummy[i : i + BATCH_SIZE]
            model(batch)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - start) * 1000 / N_COST_SAMPLES
    return elapsed_ms


class _IndexedImageDataset(Dataset):
    """Dataset that loads images by index from a cached vision dataset."""

    def __init__(self, indices, labels, dataset_name, split, transform):
        self.indices = indices
        self.labels = labels
        self.dataset_name = dataset_name
        self.split = split
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        img = _load_image_from_dataset(
            self.dataset_name, self.split, self.indices[idx]
        )
        tensor = self.transform(img)
        return tensor, self.labels[idx]


def _finetune(model: nn.Module, X_train, y_train, n_classes: int,
              dataset_name=None, split="train"):
    """Fine-tune final layer."""
    model = model.to(DEVICE)
    model.train()

    # Freeze all but final layer
    for param in model.parameters():
        param.requires_grad = False
    final_layer = list(model.children())[-1]
    if isinstance(final_layer, nn.Sequential):
        final_layer = final_layer[-1]
    for param in final_layer.parameters():
        param.requires_grad = True

    if dataset_name is not None:
        # Index-based dataset: load images on the fly
        ds = _IndexedImageDataset(
            X_train, y_train.astype(np.int64),
            dataset_name, split, STANDARD_TRANSFORM,
        )
        loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    else:
        # CIFAR-100: flattened pixel arrays
        imgs = X_train.reshape(-1, 32, 32, 3).transpose(0, 3, 1, 2).astype(np.float32)
        dataset = TensorDataset(
            torch.from_numpy(imgs),
            torch.from_numpy(y_train.astype(np.int64)),
        )
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=FINETUNE_LR)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(FINETUNE_EPOCHS):
        total_loss = 0.0
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
            optimizer.zero_grad()
            out = model(X_batch)
            loss = criterion(out, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"    Epoch {epoch+1}/{FINETUNE_EPOCHS}, loss={total_loss/len(loader):.4f}")

    model.eval()
    return model


def _replace_classifier(model, n_classes, arch_name):
    """Replace the final classification layer to output n_classes."""
    if hasattr(model, "fc"):
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, n_classes)
    elif hasattr(model, "classifier"):
        if isinstance(model.classifier, nn.Sequential):
            in_features = model.classifier[-1].in_features
            model.classifier[-1] = nn.Linear(in_features, n_classes)
        else:
            in_features = model.classifier.in_features
            model.classifier = nn.Linear(in_features, n_classes)
    elif hasattr(model, "heads"):
        # ViT
        in_features = model.heads.head.in_features
        model.heads.head = nn.Linear(in_features, n_classes)
    return model


def build_vision_portfolio(X_train, y_train, n_classes, dataset_name=None, split="train"):
    """Build and fine-tune vision model portfolio.

    For CIFAR-100 (dataset_name=None): uses flattened pixel arrays.
    For ImageNet/Food-101/CUB-200: uses index-based loading from cached datasets.
    For ImageNet-1K (1000 classes): skips fine-tuning (pretrained heads already match).
    """
    arch_specs = [
        ("MobileNetV2", tv_models.mobilenet_v2, tv_models.MobileNet_V2_Weights.DEFAULT),
        ("ResNet18", tv_models.resnet18, tv_models.ResNet18_Weights.DEFAULT),
        ("ResNet50", tv_models.resnet50, tv_models.ResNet50_Weights.DEFAULT),
        ("EfficientNet_B0", tv_models.efficientnet_b0, tv_models.EfficientNet_B0_Weights.DEFAULT),
        ("EfficientNet_B4", tv_models.efficientnet_b4, tv_models.EfficientNet_B4_Weights.DEFAULT),
        ("ViT_B_16", tv_models.vit_b_16, tv_models.ViT_B_16_Weights.DEFAULT),
    ]

    is_cifar = dataset_name is None
    skip_finetune = (n_classes == 1000)  # ImageNet pretrained heads already have 1000 classes

    portfolio = []
    for name, arch_fn, weights in arch_specs:
        print(f"  Loading {name}...")
        model = arch_fn(weights=weights)

        if not skip_finetune:
            model = _replace_classifier(model, n_classes, name)
            print(f"  Fine-tuning {name}...")
            model = _finetune(model, X_train, y_train, n_classes,
                              dataset_name=dataset_name, split=split)

        cost_ms = _measure_cost(model)

        if is_cifar:
            transform = CIFAR_TRANSFORM
        else:
            transform = STANDARD_TRANSFORM

        wrapper = TorchModelWrapper(
            model, cost_ms=cost_ms, transform=transform,
            dataset_name=dataset_name, split=split,
        )
        portfolio.append((name, wrapper))
        print(f"    {name}: cost={cost_ms:.3f} ms/sample")

    portfolio.sort(key=lambda x: x[1].cost)
    return portfolio


def run_experiment(dataset, method, epsilon, n_folds, output_dir, db_conn=None):
    """Run vision experiment."""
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

    X_all = np.concatenate([X_train, X_val], axis=0)
    y_all = np.concatenate([y_train, y_val], axis=0)

    fold_results = []
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_SEED)

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_all, y_all)):
        print(f"\n--- Fold {fold_idx + 1}/{n_folds} ---")
        X_tr, y_tr = X_all[train_idx], y_all[train_idx]
        X_vl, y_vl = X_all[val_idx], y_all[val_idx]

        # Determine if index-based (ImageNet/Food-101/CUB-200) or pixel-based (CIFAR-100)
        ds_name = dataset if dataset in ("imagenet", "food101", "cub200") else None
        portfolio = build_vision_portfolio(X_tr, y_tr, n_classes,
                                           dataset_name=ds_name, split="train")
        model_names = [name for name, _ in portfolio]
        models = [wrapper for _, wrapper in portfolio]
        role_model_idx = len(models) - 1

        # For index-based datasets, switch wrapper split for test data
        test_split = "val" if dataset == "imagenet" else "test"

        if method in ("nomad", "nomad_global", "nomad_fixed"):
            cascade = NomadCascade(
                models=models, role_model_idx=role_model_idx, epsilon=epsilon,
                safety_scope="global" if method == "nomad_global" else "per_class",
                dynamic_reorder=method != "nomad_fixed",
            )
            cascade.fit(X_vl, y_vl)  # val indices are from train split, wrappers already set
            # Switch to test split for prediction
            if ds_name is not None:
                for m in models:
                    m.split = test_split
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
            # Switch to test split for classification
            if ds_name is not None:
                for m in models:
                    m.split = test_split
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

    # Aggregate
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
    parser = argparse.ArgumentParser(description="Run vision experiments.")
    parser.add_argument("--dataset", type=str, default="imagenet",
                        choices=["cifar100", "imagenet", "food101", "cub200"])
    parser.add_argument("--method", type=str, default="nomad")
    parser.add_argument("--epsilon", type=float, default=0.10)
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--output_dir", type=str, default="results/")
    parser.add_argument("--db_url", type=str, default=None, help="Postgres URL (overrides DATABASE_URL env var).")
    return parser.parse_args()


def main():
    args = parse_args()

    db_conn = None
    if args.db_url:
        os.environ["DATABASE_URL"] = args.db_url
    if os.environ.get("DATABASE_URL"):
        from db.connection import init_db, get_connection
        init_db()
        db_conn = get_connection().__enter__()

    run_experiment(args.dataset, args.method, args.epsilon, args.n_folds, args.output_dir, db_conn=db_conn)


if __name__ == "__main__":
    main()
