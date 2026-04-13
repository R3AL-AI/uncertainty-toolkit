from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader

from .datasets import LabelMappedSubset


@dataclass(frozen=True)
class RouterModel:
    """One candidate model for uncertainty-aware routing.

    The epistemic estimator is required because it supplies predictions,
    probabilities, and model uncertainty.  The aleatoric estimator is optional;
    when absent, Ua is treated as zero for that model.
    """

    name: str
    epistemic_estimator: object
    aleatoric_estimator: object | None = None


@dataclass
class RoutingResult:
    predictions: torch.Tensor
    routes: torch.Tensor
    routing_score: torch.Tensor
    probabilities: torch.Tensor | None = None
    model_probabilities: torch.Tensor | None = None
    selected_model: torch.Tensor | None = None
    model_names: tuple[str, ...] = ()
    model_scores: torch.Tensor | None = None
    model_weights: torch.Tensor | None = None
    epistemic_scores: torch.Tensor | None = None
    aleatoric_scores: torch.Tensor | None = None
    ece: float | None = None


def routing_performance_table(
    result: RoutingResult,
    labels: torch.Tensor,
    n_bins: int = 15,
) -> list[dict[str, float | str]]:
    """Summarize individual routed models and the final routed/fused output."""
    if result.model_probabilities is None:
        raise ValueError("RoutingResult does not contain per-model probabilities.")
    if result.probabilities is None:
        raise ValueError("RoutingResult does not contain final probabilities.")

    labels = labels.cpu()
    rows: list[dict[str, float | str]] = []

    for idx, name in enumerate(result.model_names):
        probs = result.model_probabilities[:, idx].cpu()
        preds = probs.argmax(dim=1)
        row = {
            "model": name,
            "accuracy": float((preds == labels).float().mean().item()),
            "ece": UncertaintyRouter._expected_calibration_error(probs, labels, n_bins=n_bins),
        }
        if result.epistemic_scores is not None:
            row["mean_ue"] = float(result.epistemic_scores[:, idx].mean().item())
        if result.aleatoric_scores is not None:
            row["mean_ua"] = float(result.aleatoric_scores[:, idx].mean().item())
        rows.append(row)

    final_probs = result.probabilities.cpu()
    final_preds = final_probs.argmax(dim=1)
    rows.append({
        "model": "soft_fusion_router",
        "accuracy": float((final_preds == labels).float().mean().item()),
        "ece": UncertaintyRouter._expected_calibration_error(final_probs, labels, n_bins=n_bins),
        "mean_ue": float(result.routing_score.mean().item()),
        "mean_ua": float("nan"),
    })
    return rows


class UncertaintyRouter:
    def __init__(
        self,
        generalist_estimator=None,
        specialist_estimator=None,
        specialist_original_labels=(0, 2, 3, 4, 6),
        batch_size=64,
        model_profiles: list[RouterModel] | tuple[RouterModel, ...] | None = None,
        alpha: float = 1.0,
        beta: float = 0.5,
        temperature: float = 1.0,
    ):
        self.model_profiles = tuple(model_profiles) if model_profiles is not None else None
        if self.model_profiles is not None and len(self.model_profiles) < 2:
            raise ValueError("model_profiles must contain at least two RouterModel entries.")

        self.generalist_estimator = generalist_estimator
        self.specialist_estimator = specialist_estimator
        self.specialist_original_labels = specialist_original_labels
        self.specialist_to_original = {
            new: old for new, old in enumerate(specialist_original_labels)
        }
        self.original_to_specialist = {
            old: new for new, old in enumerate(specialist_original_labels)
        }
        self.batch_size = batch_size
        self.alpha = alpha
        self.beta = beta
        self.temperature = temperature

    def _map_specialist_predictions(self, specialist_predictions: torch.Tensor) -> torch.Tensor:
        mapped = specialist_predictions.clone()
        for specialist_label, original_label in self.specialist_to_original.items():
            mapped[specialist_predictions == specialist_label] = original_label
        return mapped

    def _extract_embeddings(self, dataloader: DataLoader) -> torch.Tensor:
        model = self.generalist_estimator.model
        device = self.generalist_estimator.device
        model.eval()
        embeddings = []

        with torch.no_grad():
            for inputs, _ in dataloader:
                inputs = inputs.to(device)

                if not all(hasattr(model, attr) for attr in ["stem", "stage1", "pool1", "expand", "stage2", "pool2", "gap", "head"]):
                    raise ValueError("Geometry routing currently requires a model with stem/stage/pool/gap/head attributes.")

                x = model.stem(inputs)
                x = model.pool1(model.stage1(x))
                x = model.pool2(model.stage2(model.expand(x)))
                x = model.gap(x)
                x = model.head[0](x)
                x = model.head[1](x)
                x = model.head[2](x)
                x = model.head[3](x)
                embeddings.append(x.cpu())

        return torch.cat(embeddings, dim=0)

    @staticmethod
    def _minmax_normalize(values: torch.Tensor) -> torch.Tensor:
        values = values.float()
        min_v = values.min()
        max_v = values.max()
        if torch.isclose(max_v, min_v):
            return torch.zeros_like(values)
        return (values - min_v) / (max_v - min_v)

    @staticmethod
    def _min_distance_to_set(embeddings: torch.Tensor, reference_mask: torch.Tensor, chunk_size: int = 1024) -> torch.Tensor:
        reference_mask = reference_mask.bool()
        if not reference_mask.any():
            return torch.full((embeddings.shape[0],), float("inf"))

        ref = embeddings[reference_mask].float()
        x = embeddings.float()
        out = []
        for start in range(0, x.shape[0], chunk_size):
            chunk = x[start:start + chunk_size]
            out.append(torch.cdist(chunk, ref).min(dim=1).values)
        return torch.cat(out, dim=0)

    @staticmethod
    def _normalize_model_scores(scores: torch.Tensor, mode: str = "global") -> torch.Tensor:
        scores = scores.float()
        if mode == "none":
            return scores
        if mode == "global":
            min_v = scores.min()
            max_v = scores.max()
            if torch.isclose(max_v, min_v):
                return torch.zeros_like(scores)
            return (scores - min_v) / (max_v - min_v)
        if mode == "per_model":
            min_v = scores.min(dim=0, keepdim=True).values
            max_v = scores.max(dim=0, keepdim=True).values
            span = (max_v - min_v).clamp_min(1e-8)
            return (scores - min_v) / span
        raise ValueError("normalization must be one of: 'global', 'per_model', 'none'.")

    @staticmethod
    def _expected_calibration_error(
        probabilities: torch.Tensor,
        labels: torch.Tensor,
        n_bins: int = 15,
    ) -> float:
        confidences, predictions = probabilities.max(dim=1)
        correct = predictions.eq(labels)
        ece = torch.zeros((), dtype=torch.float32)
        boundaries = torch.linspace(0.0, 1.0, n_bins + 1)

        for low, high in zip(boundaries[:-1], boundaries[1:]):
            if high == 1.0:
                in_bin = (confidences >= low) & (confidences <= high)
            else:
                in_bin = (confidences >= low) & (confidences < high)
            if not in_bin.any():
                continue
            bin_conf = confidences[in_bin].mean()
            bin_acc = correct[in_bin].float().mean()
            ece = ece + in_bin.float().mean() * (bin_conf - bin_acc).abs()

        return float(ece.item())

    def _route_model_profiles(
        self,
        dataloader,
        method: str,
        alpha: float | None,
        beta: float | None,
        temperature: float | None,
        normalization: str,
        ece_bins: int,
    ) -> RoutingResult:
        if self.model_profiles is None:
            raise ValueError("model_profiles are required for N-model routing.")

        alpha = self.alpha if alpha is None else alpha
        beta = self.beta if beta is None else beta
        temperature = self.temperature if temperature is None else temperature
        if temperature <= 0:
            raise ValueError("temperature must be positive.")

        ep_results = [profile.epistemic_estimator.estimate(dataloader) for profile in self.model_profiles]
        al_results = [
            profile.aleatoric_estimator.estimate(dataloader)
            if profile.aleatoric_estimator is not None else None
            for profile in self.model_profiles
        ]

        labels = ep_results[0].labels
        if any(not torch.equal(result.labels, labels) for result in ep_results[1:]):
            raise ValueError("All routed model estimators must return labels in the same order.")
        mean_probs = torch.stack([result.mean_probs.float() for result in ep_results], dim=1)
        epistemic = torch.stack([result.mutual_information.float() for result in ep_results], dim=1)
        aleatoric = []
        for ep_result, al_result in zip(ep_results, al_results):
            if al_result is None:
                aleatoric.append(torch.zeros_like(ep_result.mutual_information.float()))
            else:
                aleatoric.append(al_result.conditional_entropy.float())
        aleatoric = torch.stack(aleatoric, dim=1)

        if any(result.mean_probs.shape != ep_results[0].mean_probs.shape for result in ep_results):
            raise ValueError("All routed models must produce probability tensors with the same shape.")

        epistemic_norm = self._normalize_model_scores(epistemic, normalization)
        aleatoric_norm = self._normalize_model_scores(aleatoric, normalization)
        model_scores = alpha * epistemic_norm + beta * aleatoric_norm

        model_names = tuple(profile.name for profile in self.model_profiles)
        mode = "hard" if method in {"uncertainty", "hard"} else method

        if mode == "hard":
            selected_model = model_scores.argmin(dim=1)
            row_idx = torch.arange(model_scores.shape[0])
            probabilities = mean_probs[row_idx, selected_model]
            predictions = probabilities.argmax(dim=1)
            routing_score = model_scores[row_idx, selected_model]
            model_weights = torch.nn.functional.one_hot(
                selected_model,
                num_classes=len(self.model_profiles),
            ).float()
        elif mode in {"soft", "soft_fusion"}:
            model_weights = torch.softmax(-model_scores / temperature, dim=1)
            probabilities = (model_weights.unsqueeze(-1) * mean_probs).sum(dim=1)
            predictions = probabilities.argmax(dim=1)
            selected_model = model_weights.argmax(dim=1)
            routing_score = (model_weights * model_scores).sum(dim=1)
        else:
            raise ValueError("For model_profiles routing, method must be 'hard' or 'soft_fusion'.")

        return RoutingResult(
            predictions=predictions,
            routes=selected_model,
            routing_score=routing_score,
            probabilities=probabilities,
            model_probabilities=mean_probs,
            selected_model=selected_model,
            model_names=model_names,
            model_scores=model_scores,
            model_weights=model_weights,
            epistemic_scores=epistemic,
            aleatoric_scores=aleatoric,
            ece=self._expected_calibration_error(probabilities, labels, n_bins=ece_bins),
        )

    def route(
        self,
        dataloader,
        threshold=0.1,
        method: str = "uncertainty",
        geometry_weight: float = 0.5,
        alpha: float | None = None,
        beta: float | None = None,
        temperature: float | None = None,
        normalization: str = "global",
        ece_bins: int = 15,
    ):
        if self.model_profiles is not None:
            return self._route_model_profiles(
                dataloader=dataloader,
                method=method,
                alpha=alpha,
                beta=beta,
                temperature=temperature,
                normalization=normalization,
                ece_bins=ece_bins,
            )

        if self.generalist_estimator is None or self.specialist_estimator is None:
            raise ValueError("Legacy routing requires generalist_estimator and specialist_estimator.")

        generalist_result = self.generalist_estimator.estimate(dataloader)
        uncertainty_score = generalist_result.mutual_information

        eligible = torch.isin(
            generalist_result.predictions,
            torch.tensor(self.specialist_original_labels)
        )

        if method == "uncertainty":
            routing_score = uncertainty_score
            route_to_specialist = eligible & (routing_score > threshold)
        elif method == "geometry":
            seed_routes = eligible & (uncertainty_score > threshold)
            target_count = int(seed_routes.sum().item())
            if target_count == 0:
                routing_score = uncertainty_score
                route_to_specialist = seed_routes
            else:
                embeddings = self._extract_embeddings(dataloader)
                distance_to_core = self._min_distance_to_set(embeddings, seed_routes)
                proximity = 1.0 - self._minmax_normalize(distance_to_core)
                norm_uncertainty = self._minmax_normalize(uncertainty_score)
                routing_score = geometry_weight * proximity + (1.0 - geometry_weight) * norm_uncertainty
                routing_score = routing_score.masked_fill(~eligible, float("-inf"))

                route_to_specialist = torch.zeros_like(eligible, dtype=torch.bool)
                eligible_indices = eligible.nonzero(as_tuple=True)[0]
                if eligible_indices.numel() > 0:
                    top_k = min(target_count, eligible_indices.numel())
                    top_scores, top_positions = torch.topk(routing_score[eligible], k=top_k)
                    route_to_specialist[eligible_indices[top_positions]] = True
                    routing_score = routing_score.masked_fill(~torch.isfinite(routing_score), 0.0)
        else:
            raise ValueError(f"Unsupported routing method '{method}'. Choose 'uncertainty' or 'geometry'.")

        predictions = generalist_result.predictions.clone()

        routed_indices = route_to_specialist.nonzero(as_tuple=True)[0]
        if routed_indices.numel() == 0:
            return RoutingResult(
                predictions=predictions,
                routes=route_to_specialist,
                routing_score=routing_score,
            )

        routed_subset = LabelMappedSubset(
            dataloader.dataset,
            indices=routed_indices.tolist(),
            label_map=self.original_to_specialist,
            unknown_label=-1,
        )

        routed_loader = DataLoader(
            routed_subset,
            batch_size=self.batch_size,
            shuffle=False,
        )

        specialist_result = self.specialist_estimator.estimate(routed_loader)
        specialist_predictions = self._map_specialist_predictions(
            specialist_result.predictions
        )
        predictions[route_to_specialist] = specialist_predictions

        return RoutingResult(
            predictions=predictions,
            routes=route_to_specialist,
            routing_score=routing_score,
        )
