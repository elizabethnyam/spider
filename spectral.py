"""Spectral graph theory layer (Paper Part II.1).

L = D - A,  x^T L x = sum_{(a,b) in E} w_ab (x_a - x_b)^2.
lambda_2 (Fiedler value) = algebraic connectivity -> baseline fragility metric.

Adds: normalized Laplacian, Fiedler-vector bisection (where the network would
split), effective resistance (which edges are load-bearing bridges), and a
fragility score comparable across graphs of different size/weight scale.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


def adjacency_from_edges(n: int, edges, weights=None, symmetric: bool = True) -> np.ndarray:
    A = np.zeros((n, n))
    weights = np.ones(len(edges)) if weights is None else np.asarray(weights, float)
    for (a, b), w in zip(edges, weights):
        A[a, b] += w
        if symmetric:
            A[b, a] += w
    return A


def laplacian(A: np.ndarray) -> np.ndarray:
    A = np.asarray(A, float)
    A = 0.5 * (A + A.T)  # risk is undirected: exposure flows both ways
    return np.diag(A.sum(1)) - A


def normalized_laplacian(A: np.ndarray) -> np.ndarray:
    A = 0.5 * (np.asarray(A, float) + np.asarray(A, float).T)
    d = A.sum(1)
    inv = np.where(d > 0, 1.0 / np.sqrt(np.where(d > 0, d, 1)), 0.0)
    return np.eye(len(A)) - inv[:, None] * A * inv[None, :]


def quadratic_form(L: np.ndarray, x: np.ndarray) -> float:
    """Dirichlet energy x^T L x: signal 'roughness' across the network."""
    return float(x @ L @ x)


def fiedler(A: np.ndarray, normalized: bool = False):
    """Return (lambda_2, fiedler_vector)."""
    L = normalized_laplacian(A) if normalized else laplacian(A)
    vals, vecs = np.linalg.eigh(L)
    return float(vals[1]), vecs[:, 1]


def spectral_bisection(A: np.ndarray):
    """Sign of the Fiedler vector = the cut the network is closest to breaking along."""
    _, v = fiedler(A)
    S = np.where(v >= 0)[0]
    T = np.where(v < 0)[0]
    Asym = 0.5 * (A + A.T)
    cut = float(Asym[np.ix_(S, T)].sum())
    return S, T, cut


def effective_resistance(A: np.ndarray) -> np.ndarray:
    """R_ab = (e_a - e_b)^T L^+ (e_a - e_b). High R on an existing edge = bridge."""
    Lp = np.linalg.pinv(laplacian(A))
    d = np.diag(Lp)
    return d[:, None] + d[None, :] - 2 * Lp


def edge_criticality(A: np.ndarray):
    """w_ab * R_ab in [0,1] (spanning-edge betweenness). 1.0 => removing it disconnects."""
    R = effective_resistance(A)
    Asym = 0.5 * (A + A.T)
    out = []
    n = len(A)
    for a in range(n):
        for b in range(a + 1, n):
            if Asym[a, b] > 0:
                out.append(((a, b), float(Asym[a, b] * R[a, b])))
    return sorted(out, key=lambda t: -t[1])


@dataclass
class FragilityReport:
    lambda2: float
    lambda2_normalized: float
    components: int
    kirchhoff_index: float
    critical_edges: list
    partition: tuple

    @property
    def fragile(self) -> bool:
        return self.components > 1 or self.lambda2_normalized < 0.05


def fragility_report(A: np.ndarray, top_k: int = 5, tol: float = 1e-9) -> FragilityReport:
    L = laplacian(A)
    vals = np.linalg.eigvalsh(L)
    comps = int((vals < tol).sum())
    l2n, _ = fiedler(A, normalized=True)
    nz = vals[vals > tol]
    kirchhoff = float(len(A) * (1.0 / nz).sum()) if len(nz) else float("inf")
    S, T, cut = spectral_bisection(A)
    return FragilityReport(
        lambda2=float(vals[1]),
        lambda2_normalized=l2n,
        components=comps,
        kirchhoff_index=kirchhoff,
        critical_edges=edge_criticality(A)[:top_k],
        partition=(S.tolist(), T.tolist(), cut),
    )
