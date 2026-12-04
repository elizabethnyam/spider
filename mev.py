"""Topological MEV detection (Paper Phase 2.1).

Why a loop? In the plain wallet->pool graph a sandwich is a star, not a cycle.
The loop appears in the *time-expanded* graph: nodes are (address, slot).
For one pool in one block:

    pool spine:       (P,0) - (P,1) - (P,2) - ...        (pool state evolves)
    trade edge:       (A,i) - (P,i)                     (address A trades at slot i)
    holding edge:     (A,i) - (A,j)                     (A's position carried from i to j)

An address that trades, waits while others trade, then trades again closes the
cycle (A,i)-(P,i)-...-(P,j)-(A,j)-(A,i). Its H1 bar in the Rips filtration on
the graph metric is born at the holding edge and dies around (j-i+3)/3; its
persistence grows with the number of trades it straddles. Every such loop is a
*structural* candidate; we then read off the direction pattern from the
representative cycle to separate sandwiches (front ‖ victim same direction,
back reversed) from benign round trips.

Multi-block persistence (paper: "> 3 blocks") is tracked separately by
`LoopTracker`: atomic sandwiches live inside one block, so the default
threshold for flagging is 1 block; the tracker exists to surface *repeat*
predators whose loops recur across blocks.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import numpy as np

from .homology import graph_distances, persistence, representative_cycle
from .mempool import Tx


@dataclass
class LoopCandidate:
    pool: str
    address: str
    slots: tuple          # (i, j) block indices of the two trades
    persistence: float
    birth: float
    straddled: list       # txs between the two legs
    front: Tx
    back: Tx


@dataclass
class SandwichAlert:
    pool: str
    attacker: str
    front: Tx
    victim: Tx
    back: Tx
    persistence: float
    score: float


def time_expanded_graph(txs: list[Tx]):
    """Build adjacency for one pool's ordered tx list. Returns (A, node_meta)."""
    txs = sorted(txs, key=lambda t: t.index)
    n_slots = len(txs)
    meta = [("POOL", s) for s in range(n_slots)]          # spine nodes 0..n-1
    node_of = {}
    for s, t in enumerate(txs):
        node_of[s] = len(meta)
        meta.append((t.sender, s))
    N = len(meta)
    A = np.zeros((N, N))
    for s in range(n_slots - 1):
        A[s, s + 1] = A[s + 1, s] = 1
    for s in range(n_slots):
        A[s, node_of[s]] = A[node_of[s], s] = 1
    by_addr = defaultdict(list)
    for s, t in enumerate(txs):
        by_addr[t.sender].append(s)
    for addr, slots in by_addr.items():
        for a, b in zip(slots[:-1], slots[1:]):   # consecutive legs of same address
            if b - a >= 2:                         # must straddle someone
                A[node_of[a], node_of[b]] = A[node_of[b], node_of[a]] = 1
    return A, meta, txs


def loop_candidates(txs_pool: list[Tx], min_persistence: float = 0.5) -> list[LoopCandidate]:
    A, meta, txs = time_expanded_graph(txs_pool)
    if len(txs) < 3:
        return []
    D = graph_distances(A, weight_as_length=False)
    dg = persistence(D, max_dim=1)
    out = []
    for bar in dg.dim(1):
        if bar.persistence < min_persistence:
            continue
        cyc = representative_cycle(D, bar)
        addr_nodes = [meta[v] for v in cyc if meta[v][0] != "POOL"]
        # the holding edge is between two nodes of the same address
        by = defaultdict(list)
        for a, s in addr_nodes:
            by[a].append(s)
        for addr, slots in by.items():
            if len(slots) >= 2:
                i, j = min(slots), max(slots)
                out.append(LoopCandidate(
                    txs[0].pool, addr, (i, j), bar.persistence, bar.birth,
                    txs[i + 1:j], txs[i], txs[j]))
                break
    return out


def classify(c: LoopCandidate) -> SandwichAlert | None:
    f, b = c.front, c.back
    if f.zero_for_one == b.zero_for_one:
        return None                               # not an unwind
    victims = [t for t in c.straddled if t.zero_for_one == f.zero_for_one and t.sender != c.address]
    if not victims:
        return None                               # nobody pushed the same way: benign round trip
    v = max(victims, key=lambda t: t.amount_in)
    # gas ordering heuristic: front bids above victim, back at/below
    gas_ok = f.gas_price >= v.gas_price
    adjacency = 1.0 / (1 + (v.index - f.index - 1))   # front right before victim
    score = c.persistence * (0.5 + 0.5 * gas_ok) * adjacency * (1 if f.min_out == 0 else 0.7)
    return SandwichAlert(c.pool, c.address, f, v, b, c.persistence, float(score))


@dataclass
class MEVDetector:
    min_persistence: float = 0.5
    min_score: float = 0.2

    def scan_block(self, txs: list[Tx]) -> list[SandwichAlert]:
        by_pool = defaultdict(list)
        for t in txs:
            by_pool[t.pool].append(t)
        alerts = []
        for pool, ptx in by_pool.items():
            for c in loop_candidates(ptx, self.min_persistence):
                a = classify(c)
                if a and a.score >= self.min_score:
                    alerts.append(a)
        return alerts


@dataclass
class LoopTracker:
    """Counts in how many blocks each address forms predatory loops."""
    min_blocks: int = 3
    seen: dict = field(default_factory=lambda: defaultdict(set))

    def update(self, block: int, alerts: list[SandwichAlert]):
        for a in alerts:
            self.seen[a.attacker].add(block)

    def repeat_predators(self):
        return {k: sorted(v) for k, v in self.seen.items() if len(v) >= self.min_blocks}


def evaluate(alerts: list[SandwichAlert], txs: list[Tx]):
    """Precision/recall against synthetic ground truth labels."""
    truth = {t.hash for t in txs if t.label == "victim"}
    pred = {a.victim.hash for a in alerts}
    tp = len(truth & pred)
    return {
        "tp": tp, "fp": len(pred - truth), "fn": len(truth - pred),
        "precision": tp / len(pred) if pred else 1.0,
        "recall": tp / len(truth) if truth else 1.0,
    }
