"""Shapley value + 'care-weighted' liquidity game (Paper Part II.4 / Phase 4).

φ_i(v) = Σ_{S⊆N\\{i}} |S|!(n-|S|-1)!/n! · (v(S∪{i}) - v(S)).

The Shapley formula itself is neutral: it only rewards care if v does. The
characteristic function below makes the paper's claim true by construction:

    v(S) = Σ_t  g( Σ_{i∈S} w_i · L_i(t) ),     g concave (depth -> slippage benefit)

* concavity: a marginal unit of liquidity is worth most when total depth is low,
  i.e. LPs who stay during stress/drawdowns earn more than fair-weather capital;
* summing over t: duration counts — liquidity that is there longer contributes
  in more periods;
* w_i: regenerative multiplier for liquidity committed to RWA/regen pools.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import factorial
from typing import Callable
import numpy as np


def shapley_exact(n: int, v: Callable[[frozenset], float]) -> np.ndarray:
    if n > 16:
        raise ValueError("exact Shapley is O(2^n); use shapley_monte_carlo")
    cache = {}

    def val(S):
        if S not in cache:
            cache[S] = v(S)
        return cache[S]

    phi = np.zeros(n)
    fn = factorial(n)
    players = range(n)
    for i in players:
        others = [j for j in players if j != i]
        for k in range(n):
            wk = factorial(k) * factorial(n - k - 1) / fn
            for S in combinations(others, k):
                S = frozenset(S)
                phi[i] += wk * (val(S | {i}) - val(S))
    return phi


def shapley_monte_carlo(n, v, samples=2000, seed=0, antithetic=True) -> np.ndarray:
    """Permutation sampling (Castro et al. 2009). Antithetic pairs (π, reverse π)
    cut variance for the near-symmetric games we use."""
    rng = np.random.default_rng(seed)
    phi = np.zeros(n)
    m = 0
    for _ in range(samples // (2 if antithetic else 1)):
        perm = rng.permutation(n)
        perms = [perm, perm[::-1]] if antithetic else [perm]
        for p in perms:
            S = frozenset()
            prev = v(S)
            for i in p:
                S = S | {i}
                cur = v(S)
                phi[i] += cur - prev
                prev = cur
            m += 1
    return phi / m


def shapley(n, v, exact_limit=12, **kw):
    return shapley_exact(n, v) if n <= exact_limit else shapley_monte_carlo(n, v, **kw)


# ------------------------------------------------------------ liquidity game
@dataclass
class LiquidityProvider:
    name: str
    liquidity: np.ndarray        # L_i(t) per period (time series)
    regenerative: bool = False   # commits to regen/RWA pools
    maintenance: float = 0.0     # non-capital care labor (keeper ops, oracle upkeep), in liquidity-equivalent units


def concave_depth(x, kind="sqrt", k=1.0):
    if kind == "sqrt":
        return np.sqrt(np.maximum(x, 0))
    if kind == "log":
        return np.log1p(np.maximum(x, 0) / k)
    raise ValueError(kind)


def make_liquidity_game(lps: list[LiquidityProvider], regen_multiplier=1.5, kind="sqrt"):
    M = np.stack([np.asarray(lp.liquidity, float) + lp.maintenance for lp in lps])
    w = np.array([regen_multiplier if lp.regenerative else 1.0 for lp in lps])
    WM = w[:, None] * M

    def v(S: frozenset) -> float:
        if not S:
            return 0.0
        return float(concave_depth(WM[list(S)].sum(0), kind).sum())

    return v


def allocate_fees(lps: list[LiquidityProvider], fee_pool: float, regen_multiplier=1.5,
                  kind="sqrt", **kw) -> dict:
    """Distribute fee_pool ∝ Shapley values (efficiency: Σφ = v(N), so shares sum to 1)."""
    v = make_liquidity_game(lps, regen_multiplier, kind)
    phi = shapley(len(lps), v, **kw)
    phi = np.maximum(phi, 0)
    share = phi / phi.sum() if phi.sum() > 0 else np.full(len(lps), 1 / len(lps))
    total_cap = np.array([np.sum(lp.liquidity) for lp in lps])
    prorata = total_cap / total_cap.sum()
    return {
        lp.name: {
            "shapley_share": float(s),
            "prorata_share": float(p),
            "payout": float(s * fee_pool),
            "care_premium": float(s - p),
        }
        for lp, s, p in zip(lps, share, prorata)
    }
