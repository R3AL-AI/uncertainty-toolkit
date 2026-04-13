from types import SimpleNamespace

import torch

from uncertainty_toolkit import RouterModel, SelectivePredictor, UncertaintyRouter


class StaticEstimator:
    def __init__(self, result):
        self.result = result

    def estimate(self, dataloader):
        return self.result


def ep_result(labels, probs, ue):
    predictions = probs.argmax(dim=1)
    return SimpleNamespace(
        labels=labels,
        predictions=predictions,
        correct=predictions.eq(labels),
        mean_probs=probs,
        mutual_information=ue,
    )


def al_result(labels, probs, ua):
    predictions = probs.argmax(dim=1)
    return SimpleNamespace(
        labels=labels,
        predictions=predictions,
        correct=predictions.eq(labels),
        mean_probs=probs,
        conditional_entropy=ua,
    )


def test_selective_predictor_abstains_high_epistemic_samples():
    labels = torch.tensor([0, 1, 0, 1])
    probs = torch.tensor([
        [0.9, 0.1],
        [0.7, 0.3],
        [0.8, 0.2],
        [0.2, 0.8],
    ])
    ue = torch.tensor([0.1, 0.9, 0.2, 0.8])
    predictor = SelectivePredictor(StaticEstimator(ep_result(labels, probs, ue)))

    result = predictor.predict(object(), strategy="epistemic_threshold", threshold=0.5)

    assert result.accepted.tolist() == [True, False, True, False]
    assert result.predictions.tolist() == [0, -1, 0, -1]
    assert ep_result(labels, probs, ue).correct.float().mean().item() == 0.75
    assert ep_result(labels, probs, ue).correct[result.accepted].float().mean().item() == 1.0


def test_selective_predictor_combines_ua_and_ue():
    labels = torch.tensor([0, 1, 0])
    probs = torch.tensor([
        [0.8, 0.2],
        [0.4, 0.6],
        [0.7, 0.3],
    ])
    ue = torch.tensor([0.1, 0.2, 0.9])
    ua = torch.tensor([0.1, 0.8, 0.1])
    predictor = SelectivePredictor(
        StaticEstimator(ep_result(labels, probs, ue)),
        StaticEstimator(al_result(labels, probs, ua)),
    )

    result = predictor.predict(
        object(),
        strategy="combined",
        threshold=0.45,
        alpha=0.5,
        beta=0.5,
    )

    assert result.accepted.tolist() == [True, False, False]


def test_uncertainty_router_hard_mode_selects_lower_uncertainty_model():
    labels = torch.tensor([0, 0, 1, 1])
    probs_a = torch.tensor([
        [0.9, 0.1],
        [0.8, 0.2],
        [0.8, 0.2],
        [0.7, 0.3],
    ])
    probs_b = torch.tensor([
        [0.4, 0.6],
        [0.3, 0.7],
        [0.1, 0.9],
        [0.2, 0.8],
    ])
    ue_a = torch.tensor([0.1, 0.1, 0.9, 0.8])
    ue_b = torch.tensor([0.8, 0.9, 0.1, 0.1])

    router = UncertaintyRouter(model_profiles=[
        RouterModel("a", StaticEstimator(ep_result(labels, probs_a, ue_a))),
        RouterModel("b", StaticEstimator(ep_result(labels, probs_b, ue_b))),
    ])

    result = router.route(object(), method="hard", alpha=1.0, beta=0.0)

    assert result.routes.tolist() == [0, 0, 1, 1]
    assert result.predictions.tolist() == labels.tolist()
    assert result.model_weights.shape == (4, 2)


def test_uncertainty_router_soft_fusion_returns_valid_weights_and_ece():
    labels = torch.tensor([0, 1])
    probs_a = torch.tensor([[0.9, 0.1], [0.6, 0.4]])
    probs_b = torch.tensor([[0.4, 0.6], [0.1, 0.9]])
    ue = torch.tensor([0.1, 0.1])
    ua_a = torch.tensor([0.1, 0.9])
    ua_b = torch.tensor([0.9, 0.1])

    router = UncertaintyRouter(model_profiles=[
        RouterModel(
            "a",
            StaticEstimator(ep_result(labels, probs_a, ue)),
            StaticEstimator(al_result(labels, probs_a, ua_a)),
        ),
        RouterModel(
            "b",
            StaticEstimator(ep_result(labels, probs_b, ue)),
            StaticEstimator(al_result(labels, probs_b, ua_b)),
        ),
    ])

    result = router.route(
        object(),
        method="soft_fusion",
        alpha=0.0,
        beta=1.0,
        temperature=0.25,
    )

    assert torch.allclose(result.model_weights.sum(dim=1), torch.ones(2))
    assert torch.allclose(result.probabilities.sum(dim=1), torch.ones(2))
    assert result.selected_model.tolist() == [0, 1]
    assert result.predictions.tolist() == labels.tolist()
    assert result.ece is not None
