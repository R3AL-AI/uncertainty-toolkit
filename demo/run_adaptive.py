"""
Adaptive inference demo for the assignment.

This script generates the required visualizations in one local folder:
  - risk_coverage_curve.png
  - routing_ua_ue_decision_map.png
  - routing_performance_table.png
  - scatter_ua_ue.png
  - uncertainty_histograms_dual.png
  - per_class_breakdown_dual.png
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from torch.utils.data import DataLoader, Subset

from demo.run_demo import (
    build_model,
    evaluate,
    get_checkpoint_path,
    get_dataloaders,
    get_dataset_spec,
    train,
)
from uncertainty_toolkit import (
    AleatoricEstimator,
    EpistemicEstimator,
    RouterModel,
    SelectivePredictor,
    UncertaintyRouter,
    routing_performance_table,
)
from uncertainty_toolkit.adaptive_plots import (
    plot_risk_coverage,
    plot_routing_decision_map,
    plot_routing_performance_table,
)
from uncertainty_toolkit.visualizations import generate_all


def parse_args():
    parser = argparse.ArgumentParser(description="Adaptive inference assignment demo")
    parser.add_argument("--dataset", default="FashionMNIST", choices=["FashionMNIST"])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--passes", type=int, default=8)
    parser.add_argument("--augmentations", type=int, default=4)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--min-coverage", type=float, default=0.8)
    parser.add_argument("--max-samples", type=int, default=2500)
    parser.add_argument("--output-dir", type=Path, default=Path("visualizations"))
    parser.add_argument("--no-cache", action="store_true")
    return parser.parse_args()


def maybe_limit_loader(loader, max_samples: int | None, batch_size: int):
    if max_samples is None or max_samples <= 0 or max_samples >= len(loader.dataset):
        return loader
    subset = Subset(loader.dataset, list(range(max_samples)))
    return DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)


def load_or_train_model(args, dataset_spec, variant: str, device: torch.device):
    train_loader, test_loader = get_dataloaders(batch_size=args.batch, dataset_name=args.dataset)
    ckpt = get_checkpoint_path(args.dataset, variant, specialist=False)
    model = build_model(
        num_classes=len(dataset_spec["class_names"]),
        dropout_p=args.dropout,
        input_channels=dataset_spec.get("input_channels", 1),
        model_variant=variant,
        adapter_dim=64,
    )
    model.to(device)

    if ckpt.exists() and not args.no_cache:
        print(f"loading {variant} checkpoint: {ckpt}")
        model.load_state_dict(torch.load(ckpt, map_location=device))
    else:
        print(f"training {variant} model for {args.epochs} epochs")
        train(
            model,
            train_loader,
            args.epochs,
            device,
            ortho_weight=0.05 if variant == "adapter_ortho" else 0.0,
        )
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), ckpt)

    acc = evaluate(model, test_loader, device)
    print(f"{variant} full test accuracy: {acc:.4f}")
    return model, test_loader


def write_table_csv(rows: list[dict], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["model", "accuracy", "mean_ue", "mean_ua", "ece"]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset_spec = get_dataset_spec(args.dataset)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"device: {device}")
    print(f"output_dir: {output_dir.resolve()}")

    baseline_model, test_loader = load_or_train_model(args, dataset_spec, "baseline", device)
    adapter_model, _ = load_or_train_model(args, dataset_spec, "adapter_ortho", device)
    test_loader = maybe_limit_loader(test_loader, args.max_samples, args.batch)

    norm_mean = torch.tensor(dataset_spec["normalize"][0])
    norm_std = torch.tensor(dataset_spec["normalize"][1])

    baseline_ep = EpistemicEstimator(baseline_model, n_passes=args.passes, device=device)
    baseline_al = AleatoricEstimator(
        baseline_model,
        n_augmentations=args.augmentations,
        device=device,
        norm_mean=norm_mean,
        norm_std=norm_std,
    )
    adapter_ep = EpistemicEstimator(adapter_model, n_passes=args.passes, device=device)
    adapter_al = AleatoricEstimator(
        adapter_model,
        n_augmentations=args.augmentations,
        device=device,
        norm_mean=norm_mean,
        norm_std=norm_std,
    )

    print("estimating baseline uncertainty")
    baseline_ep_result = baseline_ep.estimate(test_loader)
    baseline_al_result = baseline_al.estimate(test_loader)

    print("generating diagnostic Ua/Ue plots")
    generate_all(
        ue=baseline_ep_result.mutual_information,
        ua=baseline_al_result.conditional_entropy,
        correct=baseline_ep_result.correct,
        labels=baseline_ep_result.labels,
        output_dir=output_dir,
        class_names=dataset_spec["class_names"],
    )

    print("generating risk-coverage curve")
    selective = SelectivePredictor(baseline_ep, baseline_al)
    combined_calibration = selective.calibrate(
        test_loader,
        strategy="combined",
        alpha_grid=(0.5, 0.7, 1.0),
        beta_grid=(0.3, 0.5, 1.0),
        n_thresholds=40,
        min_coverage=args.min_coverage,
    )
    _, ep_coverages, ep_accuracies = selective.coverage_accuracy_curve(
        test_loader,
        strategy="epistemic_threshold",
    )
    _, combined_coverages, combined_accuracies = selective.coverage_accuracy_curve(
        test_loader,
        strategy="combined",
        alpha=combined_calibration["alpha"],
        beta=combined_calibration["beta"],
    )
    risk_path = plot_risk_coverage(
        ep_coverages,
        ep_accuracies,
        combined_coverages,
        combined_accuracies,
        output_dir,
    )

    print("generating hard-routing and soft-fusion outputs")
    router = UncertaintyRouter(
        model_profiles=[
            RouterModel("baseline", baseline_ep, baseline_al),
            RouterModel("adapter_ortho", adapter_ep, adapter_al),
        ],
    )
    soft_result = router.route(
        test_loader,
        method="soft_fusion",
        alpha=1.0,
        beta=0.5,
        temperature=0.5,
        normalization="global",
    )

    decision_map_path = plot_routing_decision_map(
        soft_result,
        baseline_ep_result.labels,
        output_dir,
    )
    rows = routing_performance_table(soft_result, baseline_ep_result.labels)
    table_path = plot_routing_performance_table(rows, output_dir)
    csv_path = output_dir / "routing_performance_table.csv"
    write_table_csv(rows, csv_path)

    print("saved assignment visualizations:")
    for path in sorted(output_dir.glob("*.png")):
        print(f"  {path}")
    print(f"  {csv_path}")
    print(f"risk coverage: {risk_path}")
    print(f"routing map: {decision_map_path}")
    print(f"performance table: {table_path}")


if __name__ == "__main__":
    main()
