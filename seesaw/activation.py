"""Activation Weighting (AW): h' = h + alpha * v at the output of one decoder block."""
from contextlib import contextmanager


def _hook(edit):
    def hook(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        changed = edit(hidden)
        return (changed, *output[1:]) if isinstance(output, tuple) else changed
    return hook


@contextmanager
def steer_last_token(model, layer, vector, alpha):
    """Generation: steer the last prompt token and every generated token."""
    if not alpha:
        yield
        return

    def edit(hidden):
        changed = hidden.clone()
        changed[:, -1, :] += vector.to(hidden.device, hidden.dtype) * alpha
        return changed

    handle = model.model.layers[layer].register_forward_hook(_hook(edit))
    try:
        yield
    finally:
        handle.remove()


@contextmanager
def steer_positions(model, layer, vector, alpha, mask):
    """Likelihood scoring: steer every position that predicts a scored token.

    Differentiable with respect to ``vector``, so BiPO training uses it too.
    """
    if not alpha:
        yield
        return

    def edit(hidden):
        delta = (alpha * vector).to(device=hidden.device, dtype=hidden.dtype)
        return hidden + mask.to(hidden.device, hidden.dtype).unsqueeze(-1) * delta

    handle = model.model.layers[layer].register_forward_hook(_hook(edit))
    try:
        yield
    finally:
        handle.remove()
