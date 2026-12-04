"""Persistent homology from scratch (Paper Part II.2).

Vietoris-Rips filtration K_{t0} ⊆ K_{t1} ⊆ ... over a finite metric space,
boundary-matrix reduction over Z/2, persistence pairs for H0 and H1, plus
representative cycles for H1 classes (so a detected loop can be mapped back
to the actual wallets/transactions that form it).

No external TDA dependency; optional `ripser` is used for speed if installed
and requested, but results are identical in content.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
import heapq
import numpy as np

INF = float("inf")


@dataclass(frozen=True)
class Bar:
    dim: int
    birth: float
    death: float
    birth_simplex: tuple = ()
    death_simplex: tuple = ()

    @property
    def persistence(self) -> float:
        return self.death - self.birth


@dataclass
class Diagram:
    bars: list = field(default_factory=list)

    def dim(self, k: int):
        return [b for b in self.bars if b.dim == k]

    def betti(self, k: int, t: float) -> int:
        return sum(1 for b in self.dim(k) if b.birth <= t < b.death)

    def as_array(self, k: int) -> np.ndarray:
        return np.array([[b.birth, b.death] for b in self.dim(k)]).reshape(-1, 2)

    def total_persistence(self, k: int, cap: float | None = None) -> float:
        s = 0.0
        for b in self.dim(k):
            d = b.death if b.death < INF else (cap if cap is not None else b.birth)
            s += d - b.birth
        return s


def pairwise_distances(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, float)
    sq = (X**2).sum(1)
    D = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * X @ X.T, 0))
    np.fill_diagonal(D, 0)
    return D


def graph_distances(A: np.ndarray, weight_as_length: bool = True) -> np.ndarray:
    """All-pairs shortest paths (Dijkstra). A[i,j]>0 means an edge; its value is
    the length if weight_as_length else every edge has length 1."""
    n = len(A)
    A = np.maximum(A, A.T)
    D = np.full((n, n), INF)
    nbrs = [np.nonzero(A[i])[0] for i in range(n)]
    for s in range(n):
        D[s, s] = 0
        pq = [(0.0, s)]
        while pq:
            d, u = heapq.heappop(pq)
            if d > D[s, u]:
                continue
            for v in nbrs[u]:
                nd = d + (A[u, v] if weight_as_length else 1.0)
                if nd < D[s, v]:
                    D[s, v] = nd
                    heapq.heappush(pq, (nd, v))
    return D


def rips_filtration(D: np.ndarray, max_dim: int = 1, threshold: float = INF):
    """Simplices up to dimension max_dim+1 (needed to kill H_max_dim classes).
    Returns list of (value, dim, simplex) sorted in filtration order."""
    n = len(D)
    simplices = [(0.0, 0, (i,)) for i in range(n)]
    edges = [(D[i, j], 1, (i, j)) for i, j in combinations(range(n), 2) if D[i, j] <= threshold]
    simplices += edges
    if max_dim >= 1:
        adj = [set() for _ in range(n)]
        for _, _, (i, j) in edges:
            adj[i].add(j)
            adj[j].add(i)
        for i, j in ((e[2]) for e in edges):
            for k in adj[i] & adj[j]:
                if k > j:
                    v = max(D[i, j], D[i, k], D[j, k])
                    simplices.append((v, 2, (i, j, k)))
    simplices.sort(key=lambda s: (s[0], s[1], s[2]))
    return simplices


def persistence(D: np.ndarray, max_dim: int = 1, threshold: float = INF) -> Diagram:
    """Standard column reduction (Edelsbrunner-Letscher-Zomorodian) over Z/2."""
    filt = rips_filtration(D, max_dim, threshold)
    index = {s[2]: i for i, s in enumerate(filt)}
    pivot_of = {}  # low row -> column
    reduced = {}
    paired = set()
    bars = []
    for j, (val, dim, simp) in enumerate(filt):
        if dim == 0:
            continue
        col = set(index[f] for f in combinations(simp, dim))
        while col:
            low = max(col)
            if low in pivot_of:
                col ^= reduced[pivot_of[low]]
            else:
                break
        if col:
            low = max(col)
            pivot_of[low] = j
            reduced[j] = col
            paired.update((low, j))
            bval, bdim, bsimp = filt[low]
            if val > bval and bdim <= max_dim:
                bars.append(Bar(bdim, bval, val, bsimp, simp))
    for i, (val, dim, simp) in enumerate(filt):
        if i not in paired and dim <= max_dim:
            bars.append(Bar(dim, val, INF, simp, ()))
    return Diagram(sorted(bars, key=lambda b: (b.dim, -b.persistence)))


def persistence_auto(D, max_dim=1, threshold=INF, prefer_ripser=False) -> Diagram:
    if prefer_ripser:
        try:
            from ripser import ripser  # type: ignore
            Dm = np.where(np.isinf(D), 1e12, D)
            res = ripser(Dm, maxdim=max_dim, distance_matrix=True, thresh=threshold)
            bars = [Bar(k, float(b), float(d)) for k, dg in enumerate(res["dgms"]) for b, d in dg]
            return Diagram(bars)
        except ImportError:
            pass
    return persistence(D, max_dim, threshold)


def representative_cycle(D: np.ndarray, bar: Bar) -> list:
    """Vertex loop for an H1 bar: the birth edge (u,v) plus the shortest u->v path
    using only edges that entered strictly before it. Good enough to name the
    participants of a loop; it is a representative, not a canonical minimum."""
    if bar.dim != 1 or len(bar.birth_simplex) != 2:
        return []
    u, v = bar.birth_simplex
    n = len(D)
    t = bar.birth
    dist = {u: 0.0}
    prev = {}
    pq = [(0.0, u)]
    while pq:
        d, a = heapq.heappop(pq)
        if a == v:
            break
        if d > dist.get(a, INF):
            continue
        for b in range(n):
            if b == a or (a, b) in ((u, v), (v, u)):
                continue
            w = D[a, b]
            if w < t or (w == t and (min(a, b), max(a, b)) < (u, v)):
                nd = d + w
                if nd < dist.get(b, INF):
                    dist[b] = nd
                    prev[b] = a
                    heapq.heappush(pq, (nd, b))
    if v not in prev:
        return [u, v]
    path = [v]
    while path[-1] != u:
        path.append(prev[path[-1]])
    return path[::-1]


def bottleneck_lite(dg1: np.ndarray, dg2: np.ndarray) -> float:
    """Cheap upper bound on bottleneck distance (greedy matching). Used only to
    measure diagram drift block-to-block, not as an exact metric."""
    def fin(d):
        d = np.asarray(d).reshape(-1, 2)
        return d[np.isfinite(d[:, 1])]
    a, b = fin(dg1), fin(dg2)
    used = set()
    worst = 0.0
    for p in a:
        best, bi = (p[1] - p[0]) / 2, None
        for i, q in enumerate(b):
            if i in used:
                continue
            c = max(abs(p[0] - q[0]), abs(p[1] - q[1]))
            if c < best:
                best, bi = c, i
        if bi is not None:
            used.add(bi)
        worst = max(worst, best)
    for i, q in enumerate(b):
        if i not in used:
            worst = max(worst, (q[1] - q[0]) / 2)
    return float(worst)
