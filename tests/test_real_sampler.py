import math

import torch

from real_sampler import ReALConfig, candidate_spans, euler_sample, real_sample


def shifted_sigmas(steps: int, shift: float = 3.0) -> list[float]:
    s = [1 - i / steps for i in range(steps + 1)]
    return [shift * v / (1 + (shift - 1) * v) for v in s]


def test_candidate_spans_matches_paper_examples():
    assert candidate_spans(6) == [6, 4, 3]
    assert candidate_spans(12) == [12, 9, 6, 3]
    assert candidate_spans(24) == [24, 18, 12, 6]


def test_constant_velocity_is_exact_and_skips():
    # Straight-line flow: every gate passes (r_loc = 0) and the result is exact.
    target = torch.randn(4, 8)
    x0 = torch.randn(4, 8)
    f = lambda x, s: x0 - target  # constant velocity, x(sigma=0) = target
    sigmas = shifted_sigmas(28)
    out = real_sample(f, x0, sigmas, ReALConfig(max_span=6))
    assert torch.allclose(out.x, target, atol=1e-5)
    assert out.nfe < 28 / 2


def test_strict_gates_reduce_to_euler():
    # q = 0 rejects every segment, so ReAL equals dense Euler (same NFE budget
    # except the carried lookahead replaces the next fresh evaluation).
    f = lambda x, s: -x * (1 + s)
    x0 = torch.randn(16)
    sigmas = shifted_sigmas(20)
    dense = euler_sample(f, x0, sigmas)
    real = real_sample(f, x0, sigmas, ReALConfig(max_span=6, q_loc=0.0, q_seg=0.0))
    assert torch.allclose(dense.x, real.x, atol=1e-6)
    assert all(kind != "segment" for _, _, kind, *_ in real.trace)


def test_nfe_count_follows_eq6():
    # Eq. 6: N = M + F; every interval is covered exactly once.
    f = lambda x, s: torch.sin(x) * s
    x0 = torch.randn(32)
    sigmas = shifted_sigmas(28)
    out = real_sample(f, x0, sigmas, ReALConfig(max_span=6, q_loc=0.7, q_seg=1.25))
    assert sum(k for _, k, *_ in out.trace) == 28
    regular = sum(1 for _, _, kind, *_ in out.trace if kind != "tail")
    fresh = 1 + sum(
        1 for prev, cur in zip(out.trace, out.trace[1:]) if prev[2] == "tail"
    )
    assert out.nfe == regular + fresh


def test_smooth_field_close_to_dense():
    f = lambda x, s: -x * (1 + 0.1 * math.cos(s))
    x0 = torch.randn(64)
    sigmas = shifted_sigmas(28)
    dense = euler_sample(f, x0, sigmas)
    real = real_sample(f, x0, sigmas, ReALConfig(max_span=6, q_loc=0.7, q_seg=1.25))
    rel = (real.x - dense.x).norm() / dense.x.norm()
    assert rel < 0.1
