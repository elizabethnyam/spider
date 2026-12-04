"""Rescue arbitrage (Paper Phase 3) — simulated execution only.

You cannot re-sign someone else's transaction, so 'fulfil the victim's trade at
a better price' is realised the way order-flow-protection relays do it:

  1. the victim's swap is placed in a private bundle *ahead* of the attacker
     (the front-run no longer has a victim to harvest),
  2. our engine back-runs the victim's own price impact, returning the pool to
     the reference price, and
  3. back-run profit is split: a rebate to the victim, the rest to the
     regenerative treasury.

Value accounting per alert:
  victim_saved    = out_clean - out_attacked        (loss the attacker would have taken)
  backrun_profit  = arbitrage on the victim's impact (valued at reference price)

This module never signs or broadcasts; `Executor` is an interface for a
bundle-relay adapter to be implemented and audited separately.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from .amm import Pool, sandwich, backrun_to_price
from .mev import SandwichAlert


class Executor(Protocol):
    def submit_bundle(self, txs: list, target_block: int) -> str: ...


class DryRunExecutor:
    def __init__(self):
        self.bundles = []

    def submit_bundle(self, txs, target_block):
        self.bundles.append((target_block, txs))
        return f"dryrun-{len(self.bundles)}"


@dataclass
class RescueResult:
    pool: str
    attacker: str
    victim: str
    victim_saved: float          # in victim's output token
    backrun_profit: float        # in token1
    victim_rebate: float
    treasury: float
    attacker_profit_denied: float


def rescue(alert: SandwichAlert, pool_before: Pool, reference_price: float | None = None,
           rebate_share: float = 0.5, gas_cost: float = 0.0) -> RescueResult:
    v, f = alert.victim, alert.front
    z = v.zero_for_one
    attacked = sandwich(pool_before, f.amount_in, v.amount_in, z)
    p = pool_before.copy()
    p.swap(v.amount_in, z)                       # victim executes first, unharmed
    ref = reference_price if reference_price is not None else pool_before.price
    _, _, profit = backrun_to_price(p, ref)
    profit = max(profit - gas_cost, 0.0)
    rebate = rebate_share * profit
    return RescueResult(
        pool=alert.pool, attacker=alert.attacker, victim=v.sender,
        victim_saved=max(attacked.victim_loss, 0.0),
        backrun_profit=profit, victim_rebate=rebate, treasury=profit - rebate,
        attacker_profit_denied=max(attacked.attacker_profit, 0.0),
    )
