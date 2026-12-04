"""Constant-product AMM (xy = k) mechanics: swaps, sandwich economics, and the
counterfactual 'protected' execution used by rescue arbitrage."""
from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass
class Pool:
    name: str
    token0: str
    token1: str
    r0: float
    r1: float
    fee: float = 0.003
    regenerative: bool = False

    @property
    def k(self):
        return self.r0 * self.r1

    @property
    def price(self):
        """token1 per token0."""
        return self.r1 / self.r0

    def quote(self, amount_in: float, zero_for_one: bool) -> float:
        a = amount_in * (1 - self.fee)
        if zero_for_one:
            return self.r1 * a / (self.r0 + a)
        return self.r0 * a / (self.r1 + a)

    def swap(self, amount_in: float, zero_for_one: bool) -> float:
        out = self.quote(amount_in, zero_for_one)
        if zero_for_one:
            self.r0 += amount_in
            self.r1 -= out
        else:
            self.r1 += amount_in
            self.r0 -= out
        return out

    def copy(self):
        return replace(self)


@dataclass
class SandwichOutcome:
    front_in: float
    attacker_profit: float      # in input token of the front-run
    victim_out_clean: float
    victim_out_attacked: float

    @property
    def victim_loss(self):
        return self.victim_out_clean - self.victim_out_attacked


def sandwich(pool: Pool, front_in: float, victim_in: float, zero_for_one: bool) -> SandwichOutcome:
    clean = pool.copy().quote(victim_in, zero_for_one)
    p = pool.copy()
    got = p.swap(front_in, zero_for_one)
    v_out = p.swap(victim_in, zero_for_one)
    back = p.swap(got, not zero_for_one)
    return SandwichOutcome(front_in, back - front_in, clean, v_out)


def optimal_sandwich(pool: Pool, victim_in: float, min_out: float, zero_for_one: bool,
                     iters: int = 80) -> SandwichOutcome:
    """Largest front-run that still lets the victim's tx clear its min_out
    (the slippage tolerance is what the attacker harvests)."""
    if pool.quote(victim_in, zero_for_one) < min_out:
        return SandwichOutcome(0.0, 0.0, pool.quote(victim_in, zero_for_one), 0.0)
    lo, hi = 0.0, (pool.r0 if zero_for_one else pool.r1) * 10
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        p = pool.copy()
        p.swap(mid, zero_for_one)
        if p.quote(victim_in, zero_for_one) >= min_out:
            lo = mid
        else:
            hi = mid
    return sandwich(pool, lo, victim_in, zero_for_one)


def backrun_to_price(pool: Pool, target_price: float):
    """Size of the swap that returns pool price (token1/token0) to target_price,
    and its profit valued at target_price (in token1). This is the clean,
    non-extractive arbitrage that remains after a large trade moves a pool."""
    # Ignoring fee for sizing (closed form), then executing with fee.
    import math
    k = pool.k
    r0_star = math.sqrt(k / target_price)
    p = pool.copy()
    if r0_star > pool.r0:   # pool has too little token0 -> sell token0 in
        amt = (r0_star - pool.r0)
        out = p.swap(amt, True)
        profit = out - amt * target_price
        return amt, True, profit
    else:                   # sell token1 in
        r1_star = math.sqrt(k * target_price)
        amt = (r1_star - pool.r1)
        if amt <= 0:
            return 0.0, True, 0.0
        out = p.swap(amt, False)
        profit = out * target_price - amt
        return amt, False, profit
