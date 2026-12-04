"""Cellular sheaves on graphs (Paper Part II.3).

F assigns a stalk F(v)=R^{d_v} to each vertex and F(e)=R^{d_e} to each edge,
with restriction maps F_{v◁e}: F(v) -> F(e). For an oriented edge e=(u->v):

    (δx)_e = F_{v◁e} x_v - F_{u◁e} x_u,         L_F = δ^T δ.

H^0 = ker δ (global sections: everyone agrees), H^1 = C^1 / im δ (obstructions).

Precise version of Proposition 3.1 used here: given observed edge data y ∈ C^1
(e.g. log exchange rates quoted on each pool/bridge), y is explainable by a
single consistent assignment of vertex states iff y ∈ im δ. Least squares
splits  y = δx* + h  with h ⟂ im δ (the harmonic / H^1 component). h ≠ 0
localizes irreducible conflict; for the constant price sheaf it is *exactly*
cycle arbitrage (sum of log-rates around a cycle ≠ 0). dim H^1 > 0 is
necessary for such conflict to exist; ‖h‖ measures how much actually does.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import numpy as np


@dataclass
class CellularSheaf:
    vertex_dims: list
    edges: list = field(default_factory=list)  # (u, v)
    edge_dims: list = field(default_factory=list)
    maps: list = field(default_factory=list)  # (F_u◁e, F_v◁e)
    vertex_labels: list | None = None
    edge_labels: list | None = None

    def add_edge(self, u, v, Fu, Fv, label=None):
        Fu, Fv = np.atleast_2d(np.asarray(Fu, float)), np.atleast_2d(np.asarray(Fv, float))
        assert Fu.shape[0] == Fv.shape[0], "edge stalk dims disagree"
        assert Fu.shape[1] == self.vertex_dims[u] and Fv.shape[1] == self.vertex_dims[v]
        self.edges.append((u, v))
        self.edge_dims.append(Fu.shape[0])
        self.maps.append((Fu, Fv))
        if label is not None:
            self.edge_labels = (self.edge_labels or [None] * (len(self.edges) - 1)) + [label]
        return len(self.edges) - 1

    @property
    def v_off(self):
        return np.concatenate([[0], np.cumsum(self.vertex_dims)]).astype(int)

    @property
    def e_off(self):
        return np.concatenate([[0], np.cumsum(self.edge_dims)]).astype(int)

    def coboundary(self) -> np.ndarray:
        vo, eo = self.v_off, self.e_off
        delta = np.zeros((eo[-1], vo[-1]))
        for k, ((u, v), (Fu, Fv)) in enumerate(zip(self.edges, self.maps)):
            delta[eo[k]:eo[k + 1], vo[u]:vo[u + 1]] -= Fu
            delta[eo[k]:eo[k + 1], vo[v]:vo[v + 1]] += Fv
        return delta

    def laplacian(self) -> np.ndarray:
        d = self.coboundary()
        return d.T @ d

    def cohomology_dims(self, tol: float = 1e-9):
        d = self.coboundary()
        r = np.linalg.matrix_rank(d, tol) if d.size else 0
        return d.shape[1] - r, d.shape[0] - r  # (dim H0, dim H1)

    def global_sections(self, tol: float = 1e-9) -> np.ndarray:
        d = self.coboundary()
        _, s, Vt = np.linalg.svd(d)
        rank = int((s > tol).sum())
        return Vt[rank:].T

    def decompose(self, y: np.ndarray):
        """y = δx* + h. Returns (x*, exact part, harmonic part h)."""
        d = self.coboundary()
        x, *_ = np.linalg.lstsq(d, y, rcond=None)
        exact = d @ x
        return x, exact, y - exact

    def edge_disagreement(self, y: np.ndarray):
        """Per-edge ‖h_e‖ — where the irreducible conflict lives."""
        _, _, h = self.decompose(y)
        eo = self.e_off
        return np.array([np.linalg.norm(h[eo[k]:eo[k + 1]]) for k in range(len(self.edges))])

    def diffuse(self, x0: np.ndarray, alpha: float = 0.1, steps: int = 100):
        """Heat flow x <- x - α L_F x: local consensus without a forced global price.
        Converges to the projection of x0 onto H^0 (if α < 2/λ_max)."""
        L = self.laplacian()
        x = np.array(x0, float)
        for _ in range(steps):
            x = x - alpha * (L @ x)
        return x


# ---------------------------------------------------------------- price sheaf
@dataclass
class Quote:
    base: str      # token you give
    quote: str     # token you get
    rate: float    # units of quote per unit of base (mid, pre-fee)
    venue: str = ""
    liquidity: float = 1.0  # used as confidence weight in the sheaf
    fee: float = 0.0


def price_sheaf(tokens: list, quotes: list[Quote], weighted: bool = True):
    """Constant 1-dim sheaf on the token/venue graph. Vertex stalk = log price in
    an implicit numeraire; edge stalk = log rate. Restriction maps are √liquidity
    so that least-squares trusts deep venues more (a weighted sheaf; cohomology
    dims are unchanged by positive scaling).

    Returns (sheaf, y) with y_e = -√w·log(rate) so that y ∈ im δ ⟺ no arbitrage.
    """
    idx = {t: i for i, t in enumerate(tokens)}
    F = CellularSheaf(vertex_dims=[1] * len(tokens), vertex_labels=list(tokens))
    y = []
    for q in quotes:
        s = math.sqrt(q.liquidity) if weighted else 1.0
        F.add_edge(idx[q.base], idx[q.quote], [[s]], [[s]], label=f"{q.base}->{q.quote}@{q.venue}")
        y.append(-s * math.log(q.rate))
    return F, np.array(y)


@dataclass
class ArbitrageSignal:
    h1_dim: int
    harmonic_norm: float
    harmonic_ratio: float     # ‖h‖ / ‖y‖  (scale-free mispricing index)
    implied_log_prices: dict
    hot_edges: list           # [(label, disagreement)]
    best_cycle: list | None   # executable cycle (token path)
    best_cycle_return: float  # gross multiplicative return after fees, -1 if none


def find_arbitrage_cycle(tokens, quotes: list[Quote]):
    """Bellman-Ford on weights -log(rate·(1-fee)); a negative cycle is a
    profitable loop. Returns (path, gross_return)."""
    n = len(tokens)
    idx = {t: i for i, t in enumerate(tokens)}
    E = [(idx[q.base], idx[q.quote], -math.log(q.rate * (1 - q.fee))) for q in quotes]
    dist = [0.0] * n
    pred = [-1] * n
    x = -1
    for _ in range(n):
        x = -1
        for u, v, w in E:
            if dist[u] + w < dist[v] - 1e-12:
                dist[v] = dist[u] + w
                pred[v] = u
                x = v
    if x == -1:
        return None, 0.0
    for _ in range(n):
        x = pred[x]
    cyc = [x]
    v = pred[x]
    while v != x:
        cyc.append(v)
        v = pred[v]
    cyc.append(x)
    cyc = cyc[::-1]
    best = {}
    for q in quotes:
        k = (q.base, q.quote)
        r = q.rate * (1 - q.fee)
        best[k] = max(best.get(k, 0), r)
    ret = 1.0
    for a, b in zip(cyc[:-1], cyc[1:]):
        ret *= best[(tokens[a], tokens[b])]
    return [tokens[i] for i in cyc], ret - 1.0


def arbitrage_signal(tokens, quotes, top_k: int = 5) -> ArbitrageSignal:
    F, y = price_sheaf(tokens, quotes)
    _, h1 = F.cohomology_dims()
    x, _, h = F.decompose(y)
    dis = F.edge_disagreement(y)
    order = np.argsort(-dis)[:top_k]
    cyc, ret = find_arbitrage_cycle(tokens, quotes)
    x = x - x[0]
    return ArbitrageSignal(
        h1_dim=int(h1),
        harmonic_norm=float(np.linalg.norm(h)),
        harmonic_ratio=float(np.linalg.norm(h) / (np.linalg.norm(y) + 1e-12)),
        implied_log_prices={t: float(x[i]) for i, t in enumerate(tokens)},  # log price vs tokens[0]
        hot_edges=[(F.edge_labels[i], float(dis[i])) for i in order if dis[i] > 1e-12],
        best_cycle=cyc,
        best_cycle_return=ret if cyc else -1.0,
    )


class H1SpikeMonitor:
    """Rolling z-score on the harmonic ratio: 'a spike in H1 norm indicates a
    mispricing standard bots haven't found yet' (Paper Phase 2.2)."""

    def __init__(self, window: int = 20, z: float = 3.0, min_obs: int = 5):
        self.window, self.z, self.min_obs = window, z, min_obs
        self.hist: list[float] = []

    def update(self, value: float):
        h = self.hist[-self.window:]
        spike, score = False, 0.0
        if len(h) >= self.min_obs:
            mu, sd = float(np.mean(h)), float(np.std(h)) + 1e-12
            score = (value - mu) / sd
            spike = score > self.z
        self.hist.append(value)
        return spike, score
