# Adaptive Inference Design Note

The adaptive layer has two independent responsibilities. `SelectivePredictor` decides whether a single model should answer or abstain. `UncertaintyRouter` decides which model should answer, or in soft-fusion mode how much each model should contribute.

For selective prediction, the epistemic-only rule abstains when mutual information is above a threshold. This targets examples where the model lacks knowledge. The combined rule uses `alpha * normalized_Ue + beta * normalized_Ua`, where `Ue` captures model uncertainty and `Ua` captures input instability under augmentations. The threshold is supplied at call time because different deployments need different coverage/accuracy tradeoffs.

For routing, the N-model path computes `Ue` and optional `Ua` for every candidate model. Hard routing selects the model with the lowest combined uncertainty score. Soft fusion converts the negative uncertainty scores into trust weights with a temperature-scaled softmax, then averages the models' probability vectors. This keeps the semantics simple: lower uncertainty means higher trust, while high aleatoric uncertainty reduces confidence instead of pretending another model can fully solve inherently ambiguous inputs.

The main limitation is score calibration. Raw `Ua` and `Ue` are not guaranteed to be on the same scale across datasets or model families, so the router supports global, per-model, or no min-max normalization. With more time, the next step would be learning/calibrating these weights on a held-out validation set and benchmarking against direct linear probes, ensembles, and test-time adaptation baselines.
