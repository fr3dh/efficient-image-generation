"""Flow-matching samplers: dense Euler baseline and ReAL.

ReAL (Yin et al., 2026, arXiv:2609.33202), Algorithm 1 "ReAL with Always-Carry
and Exact Tail Handling". Both samplers are model-independent: they take a
velocity function ``f(x, sigma) -> v`` and a decreasing sigma schedule
``sigma_0 > ... > sigma_T`` (diffusers' ``scheduler.sigmas``, which already
includes the timestep shift and ends at 0).

Every call to ``f`` counts as one NFE. With classifier-free guidance, ``f``
should evaluate the conditional and unconditional branches in one batched
forward pass, which the paper also counts as a single NFE.
"""

from dataclasses import dataclass, field
from typing import Callable

import torch

Velocity = Callable[[torch.Tensor, float], torch.Tensor]

EPS_V = 1e-8
EPS_SIGMA = 1e-8


@dataclass(frozen=True)
class ReALConfig:
    max_span: int = 6       # K: largest candidate segment, in schedule intervals (K >= 3)
    q_loc: float = 0.70     # local gate threshold on r_loc
    q_seg: float = 0.90     # segment gate threshold on r_seg

    def __post_init__(self):
        if self.max_span < 3:
            raise ValueError("ReAL requires max_span (K) >= 3")


@dataclass
class SampleResult:
    x: torch.Tensor
    nfe: int
    # One entry per loop iteration: (start index i, intervals advanced, kind[, r_loc])
    trace: list = field(default_factory=list)


def _rms(v: torch.Tensor) -> torch.Tensor:
    return v.float().pow(2).mean().sqrt()


def candidate_spans(k_avail: int) -> list[int]:
    """Eq. 5: distinct {K_a, 3K_a/4, K_a/2, K_a/4} (floored, min 3), descending."""
    spans = {k_avail, max(3, 3 * k_avail // 4), max(3, k_avail // 2), max(3, k_avail // 4)}
    return sorted(spans, reverse=True)


def _step(x: torch.Tensor, d_sigma: float, v: torch.Tensor) -> torch.Tensor:
    """x + d_sigma * v in float32, stored back in x's dtype (matches diffusers)."""
    return (x.float() + d_sigma * v.float()).to(x.dtype)


def euler_sample(f: Velocity, x: torch.Tensor, sigmas: list[float]) -> SampleResult:
    """Dense reference: x_{i+1} = x_i + (sigma_{i+1} - sigma_i) f(x_i, sigma_i)."""
    result = SampleResult(x=x, nfe=0)
    for i in range(len(sigmas) - 1):
        v = f(x, sigmas[i])
        x = _step(x, sigmas[i + 1] - sigmas[i], v)
        result.nfe += 1
        result.trace.append((i, 1, "euler"))
    result.x = x
    return result


def real_sample(f: Velocity, x: torch.Tensor, sigmas: list[float], cfg: ReALConfig) -> SampleResult:
    """ReAL, Algorithm 1 (always-carry, exact tail handling)."""
    T = len(sigmas) - 1
    result = SampleResult(x=x, nfe=0)
    carry = None
    i = 0
    while i < T:
        # Step 1: velocity at x_i, reusing the carried lookahead when available.
        if carry is None:
            u = f(x, sigmas[i])
            result.nfe += 1
        else:
            u, carry = carry, None

        # Step 2: Euler predictor to sigma_{i+1}.
        d_sigma = sigmas[i + 1] - sigmas[i]
        z = _step(x, d_sigma, u)
        k_avail = min(cfg.max_span, T - i)

        # Step 3: tail. Too few intervals left for a segment; plain step, no carry.
        if k_avail < 3:
            x = z
            result.trace.append((i, 1, "tail"))
            i += 1
            continue

        # Step 4: shared lookahead (one NFE), reused by every candidate span.
        w = f(z, sigmas[i + 1])
        result.nfe += 1
        r_loc = (_rms(u - w) / (_rms(u) + EPS_V)).item()

        # Step 5: pick the longest span that passes the segment gate (Eq. 4).
        k_star = 1
        if r_loc <= cfg.q_loc:
            h = abs(d_sigma)
            for k in candidate_spans(k_avail):
                span = abs(sigmas[i + k] - sigmas[i + 1])
                if span / (h + EPS_SIGMA) * r_loc <= cfg.q_seg:
                    k_star = k
                    break

        # Step 6: advance. Corrected endpoint (Eq. 2) or single-interval fallback.
        if k_star == 1:
            x = z
            result.trace.append((i, 1, "fallback", r_loc))
        else:
            x = _step(z, sigmas[i + k_star] - sigmas[i + 1], w)
            result.trace.append((i, k_star, "segment", r_loc))

        # Step 7: always carry the lookahead velocity.
        carry = w
        i += k_star

    result.x = x
    return result
