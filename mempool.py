"""Mempool model + synthetic generator (Paper Phase 1.1).

Real ingestion would subscribe to `eth_subscribe('newPendingTransactions')` and
decode router calldata; that adapter is `MempoolSource`. For research/backtests
we ship a generator that produces realistic per-block swap flow with injected
sandwich attacks *and* benign look-alikes (round-trippers, arbitrageurs) so the
detector's precision is actually tested.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Protocol
import numpy as np

from .amm import Pool, optimal_sandwich


@dataclass
class Tx:
    hash: str
    sender: str
    pool: str
    zero_for_one: bool
    amount_in: float
    min_out: float
    block: int
    index: int               # position in block ordering
    gas_price: float = 1.0
    label: str = "user"      # ground truth for synthetic data: user|front|back|victim|roundtrip


class MempoolSource(Protocol):
    def pending(self, block: int) -> list[Tx]: ...


def _h(rng):
    return "0x" + "".join(rng.choice(list("0123456789abcdef"), 10))


@dataclass
class SyntheticMempool:
    pools: dict
    n_users: int = 300
    tx_per_block: int = 40
    sandwich_rate: float = 0.15          # P(a large user swap gets sandwiched)
    roundtrip_rate: float = 0.05         # benign same-address buy/sell around others
    n_attackers: int = 4
    slippage: tuple = (0.005, 0.03)
    seed: int = 0
    rng: np.random.Generator = field(init=False)

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)
        self.users = [f"user{i}" for i in range(self.n_users)]
        self.attackers = [f"mevbot{i}" for i in range(self.n_attackers)]

    def block(self, b: int) -> list[Tx]:
        rng = self.rng
        names = list(self.pools)
        seq: list[Tx] = []
        for _ in range(self.tx_per_block):
            pname = names[rng.integers(len(names))]
            pool: Pool = self.pools[pname]
            z = bool(rng.random() < 0.5)
            depth = pool.r0 if z else pool.r1
            amt = float(depth * rng.lognormal(-6.0, 1.2))
            slip = float(rng.uniform(*self.slippage))
            user = self.users[rng.integers(len(self.users))]
            q = pool.quote(amt, z)
            tx = Tx(_h(rng), user, pname, z, amt, q * (1 - slip), b, 0)
            r = rng.random()
            if r < self.sandwich_rate and amt > depth * 0.002:
                sw = optimal_sandwich(pool, amt, tx.min_out, z)
                if sw.attacker_profit > 0:
                    atk = self.attackers[rng.integers(len(self.attackers))]
                    tx.label = "victim"
                    front = Tx(_h(rng), atk, pname, z, sw.front_in, 0.0, b, 0, 2.0, "front")
                    p = pool.copy()
                    got = p.swap(sw.front_in, z)
                    back = Tx(_h(rng), atk, pname, not z, got, 0.0, b, 0, 0.9, "back")
                    seq += [front, tx, back]
                    continue
            if r > 1 - self.roundtrip_rate:
                # benign: user trades, someone else trades the *opposite* way, user unwinds
                other = self.users[rng.integers(len(self.users))]
                mid = Tx(_h(rng), other, pname, not z, amt * 0.5, 0.0, b, 0)
                unwind = Tx(_h(rng), user, pname, not z, q, 0.0, b, 0, label="roundtrip")
                tx.label = "roundtrip"
                seq += [tx, mid, unwind]
                continue
            seq.append(tx)
        for i, t in enumerate(seq):
            t.index = i
        return seq

    def apply(self, txs: Iterable[Tx]):
        """Execute in order against pool state (so the world evolves block to block)."""
        for t in sorted(txs, key=lambda t: t.index):
            p = self.pools[t.pool]
            if p.quote(t.amount_in, t.zero_for_one) >= t.min_out:
                p.swap(t.amount_in, t.zero_for_one)
