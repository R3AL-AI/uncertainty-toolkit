"""
demo/run_demo.py
----------------
End-to-end demonstration on Fashion-MNIST — Parts 1, 2, and 3.

Steps
~~~~~
1. Download Fashion-MNIST (cached after first run).
2. Train a small ResNet classifier (or load a cached checkpoint).
3. Part 1 — Run EpistemicEstimator (MC Dropout) on the full test set.
4. Part 2 — Run AleatoricEstimator (augmentation disagreement) on the
            full test set.  Uses the same frozen model, no fine-tuning.
5. Part 3 — Produce all three diagnostic plots and save to
            ``visualizations/``.

Run
~~~
    python demo/run_demo.py [--epochs N] [--passes T] [--augmentations K]
                            [--batch B] [--dropout P] [--no-cache]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as T

from uncertainty_toolkit import EpistemicEstimator, AleatoricEstimator
from uncertainty_toolkit.model import FashionMNISTResNet, GeometryAdapterResNet
from uncertainty_toolkit.paths import resolve_named_output
from uncertainty_toolkit.visualizations import generate_all
from uncertainty_toolkit.datasets import LabelMappedSubset


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DATASET_SPECS = {
    "FashionMNIST": {
        "dataset_cls": torchvision.datasets.FashionMNIST,
        "class_names": [
            "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
            "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
        ],
        "normalize": ((0.2860,), (0.3530,)),
        "specialist_labels": (0, 2, 3, 4, 6),
    },
    "MNIST": {
        "dataset_cls": torchvision.datasets.MNIST,
        "class_names": [str(i) for i in range(10)],
        "normalize": ((0.1307,), (0.3081,)),
        "specialist_labels": (3, 5, 8, 9),
    },
    "KMNIST": {
        "dataset_cls": torchvision.datasets.KMNIST,
        "class_names": [f"Class {i}" for i in range(10)],
        "normalize": ((0.1918,), (0.3483,)),
        "specialist_labels": (2, 3, 4, 5, 7),
        "input_channels": 1,
    },
    "CIFAR10": {
        "dataset_cls": torchvision.datasets.CIFAR10,
        "class_names": [
            "airplane", "automobile", "bird", "cat", "deer",
            "dog", "frog", "horse", "ship", "truck",
        ],
        "normalize": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        "specialist_labels": (3, 4, 5, 7),
        "input_channels": 3,
    },
    "SVHN": {
        "dataset_cls": torchvision.datasets.SVHN,
        "class_names": [str(i) for i in range(10)],
        "normalize": ((0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970)),
        "specialist_labels": (3, 5, 8, 9),
        "input_channels": 3,
        "train_split": "train",
        "test_split": "test",
    },
}

DATA_DIR  = Path(__file__).parent.parent / "data"
CHECKPOINT_DIR = Path(__file__).parent.parent / "checkpoints"
def get_dataset_spec(dataset_name: str):
    if dataset_name not in DATASET_SPECS:
        raise ValueError(f"Unsupported dataset '{dataset_name}'. Choose from {sorted(DATASET_SPECS)}")
    return DATASET_SPECS[dataset_name]


def slugify_dataset_name(dataset_name: str) -> str:
    return dataset_name.replace("-", "_").lower()


def get_generalist_checkpoint_path(dataset_name: str) -> Path:
    if dataset_name == "FashionMNIST":
        return CHECKPOINT_DIR / "fashion_mnist.pt"
    slug = slugify_dataset_name(dataset_name)
    return CHECKPOINT_DIR / f"{slug}.pt"


def get_specialist_checkpoint_path(dataset_name: str) -> Path:
    if dataset_name == "FashionMNIST":
        return CHECKPOINT_DIR / "fashion_mnist_specialist_apparel.pt"
    slug = slugify_dataset_name(dataset_name)
    return CHECKPOINT_DIR / f"{slug}_specialist.pt"


def get_checkpoint_path(dataset_name: str, model_variant: str, specialist: bool = False) -> Path:
    base_path = (
        get_specialist_checkpoint_path(dataset_name)
        if specialist
        else get_generalist_checkpoint_path(dataset_name)
    )
    if model_variant == "baseline":
        return base_path
    stem = base_path.stem
    suffix = base_path.suffix
    return base_path.with_name(f"{stem}_{model_variant}{suffix}")


def get_results_root(root_name: str | None = None) -> Path:
    return resolve_named_output(root_name)


def get_visualization_dir(dataset_name: str, root_name: str | None = None) -> Path:
    root = get_results_root(root_name)
    if dataset_name == "FashionMNIST":
        return root
    return root / slugify_dataset_name(dataset_name)


CKPT_PATH = get_generalist_checkpoint_path("FashionMNIST")
VIZ_DIR = get_visualization_dir("FashionMNIST")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def _build_transforms(dataset_name: str):
    spec = get_dataset_spec(dataset_name)
    mean, std = spec["normalize"]
    if spec.get("input_channels", 1) == 3:
        train_tf = T.Compose([
            T.RandomHorizontalFlip(),
            T.RandomCrop(32, padding=4),
            T.ToTensor(),
            T.Normalize(mean, std),
        ])
    else:
        train_tf = T.Compose([
            T.RandomHorizontalFlip(),
            T.RandomAffine(degrees=10, translate=(0.1, 0.1)),
            T.ToTensor(),
            T.Normalize(mean, std),
        ])
    test_tf = T.Compose([
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
    return train_tf, test_tf


def _target_transform(dataset_name: str):
    if dataset_name == "SVHN":
        return lambda y: 0 if int(y) == 10 else int(y)
    return None


def _should_download_dataset(dataset_name: str) -> bool:
    dataset_dir = DATA_DIR / dataset_name
    raw_dir = dataset_dir / "raw"
    if not raw_dir.exists():
        return True
    return not any(raw_dir.iterdir())


def _build_dataset(dataset_name: str, train: bool, transform):
    spec = get_dataset_spec(dataset_name)
    dataset_cls = spec["dataset_cls"]
    download = _should_download_dataset(dataset_name)
    target_transform = _target_transform(dataset_name)

    if dataset_name == "SVHN":
        split = spec["train_split"] if train else spec["test_split"]
        return dataset_cls(
            DATA_DIR,
            split=split,
            download=download,
            transform=transform,
            target_transform=target_transform,
        )

    return dataset_cls(
        DATA_DIR,
        train=train,
        download=download,
        transform=transform,
        target_transform=target_transform,
    )


def get_specialist_dataloaders(batch_size=256, dataset_name: str = "FashionMNIST", keep_labels=None):
    """Download (if needed) and return train/test DataLoaders."""
    spec = get_dataset_spec(dataset_name)
    if keep_labels is None:
        keep_labels = spec["specialist_labels"]
    train_tf, test_tf = _build_transforms(dataset_name)
    train_ds = _build_dataset(dataset_name, train=True, transform=train_tf)
    test_ds  = _build_dataset(dataset_name, train=False, transform=test_tf)

    label_map = {old: new for new, old in enumerate(keep_labels)}
    filtered_train_ds = LabelMappedSubset(
        train_ds,
        keep_labels=keep_labels,
        label_map=label_map,
    )
    filtered_test_ds = LabelMappedSubset(
        test_ds,
        keep_labels=keep_labels,
        label_map=label_map,
    )

    train_loader = DataLoader(filtered_train_ds, batch_size=batch_size, shuffle=True,  num_workers=2, pin_memory=True)
    test_loader  = DataLoader(filtered_test_ds,  batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    print(f"[specialist data:{dataset_name}] train: {len(filtered_train_ds):,} samples   test: {len(filtered_test_ds):,} samples")
    return train_loader, test_loader


def get_dataloaders(batch_size: int = 256, dataset_name: str = "FashionMNIST"):
    """Download (if needed) and return train/test DataLoaders."""
    spec = get_dataset_spec(dataset_name)
    train_tf, test_tf = _build_transforms(dataset_name)
    train_ds = _build_dataset(dataset_name, train=True, transform=train_tf)
    test_ds  = _build_dataset(dataset_name, train=False, transform=test_tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    print(f"[data:{dataset_name}] train: {len(train_ds):,} samples   test: {len(test_ds):,} samples")
    return train_loader, test_loader


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def build_model(
    num_classes: int,
    dropout_p: float,
    input_channels: int,
    model_variant: str = "baseline",
    adapter_dim: int = 64,
):
    if model_variant == "adapter_ortho":
        return GeometryAdapterResNet(
            num_classes=num_classes,
            dropout_p=dropout_p,
            input_channels=input_channels,
            adapter_dim=adapter_dim,
        )
    return FashionMNISTResNet(
        num_classes=num_classes,
        dropout_p=dropout_p,
        input_channels=input_channels,
    )


def train(
    model: nn.Module,
    loader: DataLoader,
    epochs: int,
    device: torch.device,
    ortho_weight: float = 0.0,
) -> None:
    """Train model in-place."""
    optimiser = torch.optim.AdamW(model.parameters(), lr=3e-2, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, max_lr=3e-2,
        steps_per_epoch=len(loader), epochs=epochs,
    )
    
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, epochs + 1):
        model.train()
        total, correct, running_loss = 0, 0, 0.0
        t0 = time.time()

        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimiser.zero_grad(set_to_none=True)
            if ortho_weight > 0.0 and hasattr(model, "forward_with_features"):
                logits, shared, adapter = model.forward_with_features(inputs)
                ce_loss = criterion(logits, labels)
                ortho_loss = model.orthogonality_penalty(shared, adapter)
                loss = ce_loss + ortho_weight * ortho_loss
            else:
                loss = criterion(model(inputs), labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            scheduler.step()

            running_loss += loss.item() * inputs.size(0)
            with torch.no_grad():
                preds = model(inputs).argmax(1)
            correct += (preds == labels).sum().item()
            total += inputs.size(0)

        acc = correct / total
        elapsed = time.time() - t0
        lr_now = scheduler.get_last_lr()[0]
        print(
            f"  Epoch {epoch:>2}/{epochs}  "
            f"loss={running_loss/total:.4f}  "
            f"train_acc={acc:.3f}  "
            f"lr={lr_now:.2e}  "
            f"({elapsed:.1f}s)"
        )


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    """Deterministic test-set accuracy."""
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            preds = model(inputs).argmax(1)
            correct += (preds == labels).sum().item()
            total += inputs.size(0)
    return correct / total


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="R3AL.AI Uncertainty Toolkit Demo — Fashion-MNIST")
    p.add_argument("--epochs",        type=int,   default=15,  help="Training epochs (default: 15)")
    p.add_argument("--passes",        type=int,   default=50,  help="MC Dropout forward passes T (default: 50)")
    p.add_argument("--augmentations", type=int,   default=20,  help="Augmented views per sample K (default: 20)")
    p.add_argument("--batch",         type=int,   default=256, help="Batch size (default: 256)")
    p.add_argument("--dropout",       type=float, default=0.3, help="Dropout probability (default: 0.3)")
    p.add_argument("--dataset",       type=str,   default="FashionMNIST", choices=sorted(DATASET_SPECS), help="Dataset to run (default: FashionMNIST)")
    p.add_argument("--model-variant", type=str,   default="baseline", choices=["baseline", "adapter_ortho"], help="Model variant to train/evaluate")
    p.add_argument("--adapter-dim",   type=int,   default=64, help="Adapter bottleneck dimension for adapter_ortho")
    p.add_argument("--ortho-weight",  type=float, default=0.05, help="Orthogonality penalty weight for adapter_ortho")
    p.add_argument("--output-root",   type=str,   default="visualizations", help="Output root folder relative to the scratch output base")
    p.add_argument("--no-cache",      action="store_true",     help="Ignore saved checkpoint and retrain")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = get_checkpoint_path(args.dataset, args.model_variant, specialist=False)
    viz_dir = get_visualization_dir(args.dataset, root_name=args.output_root)
    dataset_spec = get_dataset_spec(args.dataset)

    print(f"\n{'='*60}")
    print(f"  R3AL.AI Uncertainty Toolkit — {args.dataset} Demo")
    print(f"{'='*60}")
    print(f"  device        : {device}")
    print(f"  dataset       : {args.dataset}")
    print(f"  epochs        : {args.epochs}")
    print(f"  MC passes (T) : {args.passes}")
    print(f"  aug views (K) : {args.augmentations}")
    print(f"  dropout       : {args.dropout}")
    print(f"{'='*60}\n")

    # ── Step 1: Data ──────────────────────────────────────────────────
    print(f"[step 1/5] Loading {args.dataset} …")
    train_loader, test_loader = get_dataloaders(batch_size=args.batch, dataset_name=args.dataset)

    # ── Step 2: Model ─────────────────────────────────────────────────
    model = build_model(
        num_classes=10,
        dropout_p=args.dropout,
        input_channels=dataset_spec.get("input_channels", 1),
        model_variant=args.model_variant,
        adapter_dim=args.adapter_dim,
    )
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    if ckpt_path.exists() and not args.no_cache:
        print(f"[step 2/5] Loading checkpoint from {ckpt_path}")
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        model.to(device)
    else:
        print(f"[step 2/5] Training for {args.epochs} epochs …")
        model.to(device)
        train(model, train_loader, args.epochs, device, ortho_weight=args.ortho_weight)
        torch.save(model.state_dict(), ckpt_path)
        print(f"  → checkpoint saved to {ckpt_path}")

    acc = evaluate(model, test_loader, device)
    print(f"  → deterministic test accuracy: {acc:.3f}")

    # ── Step 3: Part 1 — Epistemic uncertainty (MC Dropout) ──────────
    print(f"\n[step 3/5] Part 1 — EpistemicEstimator  (T={args.passes} passes) …")
    t0 = time.time()
    ep_estimator = EpistemicEstimator(
        model,
        n_passes=args.passes,
        device=device,
        keep_raw=False,
    )
    ep_result = ep_estimator.estimate(test_loader)
    print(f"  → elapsed               : {time.time()-t0:.1f}s")
    print(f"  → MC Dropout accuracy   : {ep_result.correct.float().mean():.3f}")
    print(f"  → mean predictive H     : {ep_result.predictive_entropy.mean():.4f}")
    print(f"  → mean mutual info (Ue) : {ep_result.mutual_information.mean():.4f}")

    ue = ep_result.mutual_information   # (N,) — epistemic uncertainty

    # ── Step 4: Part 2 — Aleatoric uncertainty (augmentation disagreement)
    print(f"\n[step 4/5] Part 2 — AleatoricEstimator  (K={args.augmentations} views) …")
    t0 = time.time()
    al_estimator = AleatoricEstimator(
        model,
        n_augmentations=args.augmentations,
        device=device,
        norm_mean=torch.tensor(dataset_spec["normalize"][0]),
        norm_std=torch.tensor(dataset_spec["normalize"][1]),
        # Default augmentation pipeline: flip + affine + blur + colour jitter
     
    )
    al_result = al_estimator.estimate(test_loader)
    print(f"  → elapsed               : {time.time()-t0:.1f}s")
    print(f"  → Aug-disagree accuracy : {al_result.correct.float().mean():.3f}")
    print(f"  → mean aug variance (Ua): {al_result.augmentation_variance.mean():.6f}")
    print(f"  → mean aug entropy      : {al_result.mean_entropy.mean():.4f}")
    print(f"  → conditional entropy (Ua) : {al_result.conditional_entropy.mean():.4f}")
    # ua = al_result.augmentation_variance   # (N,) — aleatoric uncertainty

    ua = al_result.conditional_entropy   # (N,) — aleatoric uncertainty

  
    correct = ep_result.correct
    labels  = ep_result.labels

    # ── Step 5: Part 3 — Visualisations ──────────────────────────────
    print(f"\n[step 5/5] Part 3 — Generating diagnostic plots → {viz_dir}/")
    viz_dir.mkdir(parents=True, exist_ok=True)

    paths = generate_all(
        ue=ue,
        ua=ua,
        correct=correct,
        labels=labels,
        output_dir=viz_dir,
        class_names=dataset_spec["class_names"],
    )

    print(f"\n{'='*60}")
    print(f"  Demo complete!  {len(paths)} plots saved:")
    for p in paths:
        print(f"    • {p}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
