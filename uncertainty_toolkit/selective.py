from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class SelectivePredictionResult:
    predictions: torch.Tensor
    accepted: torch.Tensor
    score: torch.Tensor


class SelectivePredictor:
    def __init__(self, epistemic_estimator, aleatoric_estimator=None, abstain_value=-1):
        self.epistemic_estimator = epistemic_estimator
        self.aleatoric_estimator = aleatoric_estimator
        self.abstain_value = abstain_value

    def _minmax_normalize(self, x, x_min=None, x_max=None, eps=1e-8):
        if x_min is None:
            x_min = x.min()
        if x_max is None:
            x_max = x.max()
        return (x - x_min) / (x_max - x_min + eps), x_min, x_max

    def predict(
        self,
        dataloader,
        strategy="epistemic_threshold",
        threshold=0.1,
        alpha=0.7,
        beta=0.3,
        eps=1e-8,
    ):
        ep_result = self.epistemic_estimator.estimate(dataloader)
        predictions = ep_result.predictions.clone()
        ue = ep_result.mutual_information

        if strategy == "epistemic_threshold":
            score = ue
        elif strategy == "combined":
            if self.aleatoric_estimator is None:
                raise ValueError("Combined strategy requires an aleatoric estimator.")
            al_result = self.aleatoric_estimator.estimate(dataloader)
            ua = al_result.conditional_entropy
            ue_norm, _, _ = self._minmax_normalize(ue, eps=eps)
            ua_norm, _, _ = self._minmax_normalize(ua, eps=eps)
            score = alpha * ue_norm + beta * ua_norm
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        accepted = score <= threshold
        predictions[~accepted] = self.abstain_value

        return SelectivePredictionResult(predictions=predictions, accepted=accepted, score=score)

    def calibrate(
        self,
        dataloader,
        strategy="combined",
        alpha_grid=(0.5, 0.7, 1.0),
        beta_grid=(0.3, 0.5, 1.0),
        n_thresholds=50,
        min_coverage=0.8,
    ):
        ep_result = self.epistemic_estimator.estimate(dataloader)
        ue = ep_result.mutual_information
        correct = ep_result.correct.float()

        if strategy == "epistemic_threshold":
            best = None
            thresholds = torch.linspace(ue.min(), ue.max(), n_thresholds)

            for threshold in thresholds:
                accepted = ue <= threshold
                coverage = accepted.float().mean().item()

                if coverage < min_coverage or accepted.sum() == 0:
                    continue

                accepted_accuracy = correct[accepted].mean().item()
                candidate = (accepted_accuracy, coverage, float(threshold))

                if best is None or candidate[0] > best[0] or (
                    candidate[0] == best[0] and candidate[1] > best[1]
                ):
                    best = candidate

            if best is None:
                raise ValueError("No epistemic threshold satisfied the coverage constraint.")

            self.epistemic_threshold = best[2]
            return {
                "accepted_accuracy": best[0],
                "coverage": best[1],
                "threshold": best[2],
            }

        if strategy != "combined":
            raise ValueError(f"Unknown strategy: {strategy}")

        if self.aleatoric_estimator is None:
            raise ValueError("Combined calibration requires an aleatoric estimator.")

        al_result = self.aleatoric_estimator.estimate(dataloader)
        ua = al_result.conditional_entropy

        ue_norm, ue_min, ue_max = self._minmax_normalize(ue)
        ua_norm, ua_min, ua_max = self._minmax_normalize(ua)

        best = None
        thresholds = torch.linspace(0.0, 1.0, n_thresholds)

        for alpha in alpha_grid:
            for beta in beta_grid:
                score = alpha * ue_norm + beta * ua_norm

                for threshold in thresholds:
                    accepted = score <= threshold
                    coverage = accepted.float().mean().item()

                    if coverage < min_coverage or accepted.sum() == 0:
                        continue

                    accepted_accuracy = correct[accepted].mean().item()

                    candidate = (accepted_accuracy, coverage, alpha, beta, float(threshold))
                    if best is None or candidate[0] > best[0] or (
                        candidate[0] == best[0] and candidate[1] > best[1]
                    ):
                        best = candidate

        if best is None:
            raise ValueError("No combined calibration setting satisfied the coverage constraint.")

        self.alpha = best[2]
        self.beta = best[3]
        self.threshold = best[4]
        self.ue_min = ue_min
        self.ue_max = ue_max
        self.ua_min = ua_min
        self.ua_max = ua_max

        return {
            "accepted_accuracy": best[0],
            "coverage": best[1],
            "alpha": best[2],
            "beta": best[3],
            "threshold": best[4],
        }

    def coverage_accuracy_curve(
        self,
        dataloader,
        strategy="epistemic_threshold",
        thresholds=None,
        alpha=1.0,
        beta=1.0,
    ):
        ep_result = self.epistemic_estimator.estimate(dataloader)
        ue = ep_result.mutual_information
        correct = ep_result.correct.float()

        if strategy == "epistemic_threshold":
            score = ue
        elif strategy == "combined":
            if self.aleatoric_estimator is None:
                raise ValueError("Combined strategy requires an aleatoric estimator.")
            al_result = self.aleatoric_estimator.estimate(dataloader)
            ua = al_result.conditional_entropy
            ue_norm, _, _ = self._minmax_normalize(ue)
            ua_norm, _, _ = self._minmax_normalize(ua)
            score = alpha * ue_norm + beta * ua_norm
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        if thresholds is None:
            thresholds = torch.linspace(score.min(), score.max(), 50)

        coverages = []
        accuracies = []

        for threshold in thresholds:
            accepted = score <= threshold
            coverage = accepted.float().mean().item()

            if accepted.sum() == 0:
                accuracy = 0.0
            else:
                accuracy = correct[accepted].mean().item()

            coverages.append(coverage)
            accuracies.append(accuracy)

        return thresholds, coverages, accuracies
