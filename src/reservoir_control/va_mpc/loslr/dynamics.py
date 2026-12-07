"""Differentiable Lake Ontario storage dynamics."""

import jax.numpy as jnp

from reservoir_control.systems.loslr.physics import CONVERSION, FLOW_SCALE

C = FLOW_SCALE * CONVERSION


def rollout(u, h0, w):
    """Water levels over the prediction horizon."""
    return h0 + jnp.cumsum((w - u) / C)
