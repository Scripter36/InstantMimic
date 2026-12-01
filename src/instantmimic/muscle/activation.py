"""Activation projection shared by MUSUBI actors and frozen decoders."""

from __future__ import annotations

import torch


def project_musubi_activation(
    latent: torch.Tensor, *, function: str, bias: float, sigmoid_gain: float
) -> torch.Tensor:
    biased = latent.float() + bias
    if function == "sigmoid":
        return (sigmoid_gain * biased).sigmoid()
    if function == "clamp":
        return biased.clamp(0.0, 1.0)
    return biased
