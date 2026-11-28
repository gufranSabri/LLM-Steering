# Integrated Gradients attribution through the detector, adapted from
# reference/papers/code/QKV-Lens/src/cam.py. IG (not Grad-CAM) because
# FlatMLP flattens (L, M) before its first learned weight -- IG differentiates
# straight through to the raw (C, L, M) input instead. Baseline is all-zeros,
# meaningful because the field is standardised (zero = each channel's
# training-set mean).

from __future__ import annotations

import torch

DEFAULT_N_STEPS = 32


def integrated_gradients(
    model: torch.nn.Module,
    images: torch.Tensor,  # (1, T, C, L, M), standardised field
    mask: torch.Tensor,    # (1, T) bool
    n_steps: int = DEFAULT_N_STEPS,
) -> tuple[torch.Tensor, float]:
    # Returns (attribution (T, C, L, M) signed, prob P(hallucinated)).
    images = images.detach()
    base = torch.zeros_like(images)
    diff = images - base

    alphas = torch.linspace(1.0 / n_steps, 1.0, n_steps, device=images.device)
    grad_sum = torch.zeros_like(images)

    with torch.no_grad():
        prob = torch.sigmoid(model(images, mask)).item()

    with torch.backends.cudnn.flags(enabled=False):
        for a in alphas:
            interpolated = (base + a * diff).clone().requires_grad_(True)
            logit = model(interpolated, mask)
            model.zero_grad(set_to_none=True)
            logit.sum().backward()
            grad_sum += interpolated.grad.detach()

    avg_grad = grad_sum / n_steps
    attribution = diff * avg_grad
    return attribution.squeeze(0), prob  # (T, C, L, M), float


def attribution_field(
    model: torch.nn.Module,
    field: torch.Tensor,  # (T, C, L, M), one response's standardised field
    n_steps: int = DEFAULT_N_STEPS,
) -> tuple[torch.Tensor, float]:
    # Per-token IG attribution, summed over channels -> (T, L, M), |.| applied
    # (we only need where/how-much, not sign, for head-picking).
    images = field.unsqueeze(0)  # (1, T, C, L, M)
    mask = torch.ones(1, field.shape[0], dtype=torch.bool, device=field.device)
    attribution, prob = integrated_gradients(model, images, mask, n_steps=n_steps)
    attribution = attribution.abs().sum(dim=1)  # (T, L, M)
    return attribution.detach(), prob
