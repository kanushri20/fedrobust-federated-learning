"""Top-k sparsification + uniform quantization with error feedback. Returns (update, residual, bytes)."""
import torch

def compress(delta, topk=1.0, bits=32, residual=None):
    x = delta + residual if residual is not None else delta
    d = x.numel(); k = d
    sp = x
    if topk < 1.0:
        k = max(1, int(topk * d)); idx = x.abs().topk(k).indices
        sp = torch.zeros_like(x); sp[idx] = x[idx]
    if bits < 32:
        L = 2 ** (bits - 1) - 1; s = sp.abs().max().clamp_min(1e-12)
        sp = torch.where(sp != 0, torch.round(sp / s * L) / L * s, sp)
    nbytes = k * bits / 8 + (4 * k if k < d else 0) + (4 if bits < 32 else 0)
    return sp, (x - sp), int(nbytes)
