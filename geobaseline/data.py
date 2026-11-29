import torch

def class_weights(train_counts, method="sqrt_inverse", max_ratio=10.0):
    counts = torch.as_tensor(train_counts, dtype=torch.float32)
    if torch.any(counts <= 0):
        raise ValueError("Every output class must have at least one training sample.")
    if method == "none":
        return torch.ones_like(counts)
    if method != "sqrt_inverse" or max_ratio < 1:
        raise ValueError("Use class_balance='none' or 'sqrt_inverse', max_weight_ratio >= 1.")
    weights = (counts.max() / counts).sqrt().clamp(max=max_ratio)
    # Expected per-example weight on the natural train distribution is one.
    # This bounds the rare/common weight ratio without oversampling singletons.
    return weights / ((weights * counts).sum() / counts.sum())
