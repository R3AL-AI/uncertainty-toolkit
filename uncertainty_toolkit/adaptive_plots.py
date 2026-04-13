from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch


def plot_risk_coverage(
    coverages_ep,
    accuracies_ep,
    coverages_comb,
    accuracies_comb,
    output_dir: Path,
):
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(coverages_ep, accuracies_ep, label="Epistemic Threshold", linewidth=2.0)
    ax.plot(coverages_comb, accuracies_comb, label="Combined Ua/Ue", linewidth=2.0)
    ax.set_xlabel("Coverage")
    ax.set_ylabel("Accepted Accuracy")
    ax.set_title("Risk-Coverage Curve")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    output_dir.mkdir(parents=True, exist_ok=True)
    out = output_dir / "risk_coverage_curve.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_routing_decision_map(routing_result, labels: torch.Tensor, output_dir: Path):
    if routing_result.epistemic_scores is None or routing_result.aleatoric_scores is None:
        raise ValueError("routing_result must contain epistemic_scores and aleatoric_scores.")
    if routing_result.selected_model is None:
        raise ValueError("routing_result must contain selected_model.")

    selected = routing_result.selected_model.long().cpu()
    row_idx = torch.arange(selected.numel())
    ue = routing_result.epistemic_scores.cpu()[row_idx, selected]
    ua = routing_result.aleatoric_scores.cpu()[row_idx, selected]
    correct = routing_result.predictions.cpu().eq(labels.cpu())
    names = routing_result.model_names or tuple(f"model_{i}" for i in range(int(selected.max().item()) + 1))
    if routing_result.model_weights is not None and routing_result.model_weights.shape[1] >= 2:
        color_value = routing_result.model_weights.cpu()[:, 1]
        color_label = f"Soft-fusion weight for {names[1]}"
    else:
        color_value = selected.float()
        color_label = "Selected model index"

    fig, ax = plt.subplots(figsize=(8, 6))
    ok = correct
    bad = ~correct
    sc = ax.scatter(
        ua[ok],
        ue[ok],
        c=color_value[ok],
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        s=22,
        alpha=0.58,
        marker="o",
        linewidths=0.0,
        label="Correct",
    )
    if bad.any():
        ax.scatter(
            ua[bad],
            ue[bad],
            c=color_value[bad],
            cmap="viridis",
            vmin=0.0,
            vmax=1.0,
            s=42,
            alpha=0.95,
            marker="x",
            linewidths=1.4,
            label="Incorrect",
        )
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label(color_label)

    ax.set_xlabel("Aleatoric uncertainty Ua")
    ax.set_ylabel("Epistemic uncertainty Ue")
    ax.set_title("Soft-Fusion Routing Map in Ua/Ue Space")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()

    output_dir.mkdir(parents=True, exist_ok=True)
    out = output_dir / "routing_ua_ue_decision_map.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_routing_performance_table(rows: list[dict], output_dir: Path):
    columns = ["model", "accuracy", "mean_ue", "mean_ua", "ece"]
    labels = ["Model", "Accuracy", "Mean Ue", "Mean Ua", "ECE"]

    def fmt(value):
        if isinstance(value, str):
            return value
        try:
            if value != value:
                return "-"
            return f"{float(value):.4f}"
        except (TypeError, ValueError):
            return "-"

    cell_text = [[fmt(row.get(column)) for column in columns] for row in rows]
    fig_height = max(2.2, 0.55 * len(rows) + 1.0)
    fig, ax = plt.subplots(figsize=(8.5, fig_height))
    ax.axis("off")
    table = ax.table(
        cellText=cell_text,
        colLabels=labels,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.35)
    ax.set_title("Soft-Fusion Routing Performance", pad=12)
    fig.tight_layout()

    output_dir.mkdir(parents=True, exist_ok=True)
    out = output_dir / "routing_performance_table.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out
