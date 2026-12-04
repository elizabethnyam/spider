import math
import numpy as np
import pytest

from topo_risk import spectral, homology, sheaf, shapley, amm


# ---------------------------------------------------------------- spectral
def test_path_graph_fiedler_closed_form():
    n = 8
    A = spectral.adjacency_from_edges(n, [(i, i + 1) for i in range(n - 1)])
    l2, _ = spectral.fiedler(A)
    assert l2 == pytest.approx(2 * (1 - math.cos(math.pi / n)))


def test_quadratic_form_matches_edge_sum():
    rng = np.random.default_rng(0)
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)]
    w = rng.random(len(edges))
    A = spectral.adjacency_from_edges(4, edges, w)
    x = rng.normal(size=4)
    direct = sum(wi * (x[a] - x[b]) ** 2 for (a, b), wi in zip(edges, w))
    assert spectral.quadratic_form(spectral.laplacian(A), x) == pytest.approx(direct)


def test_bridge_edge_is_critical():
    # two triangles joined by one bridge (2-3)
    edges = [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5), (2, 3)]
    A = spectral.adjacency_from_edges(6, edges)
    top = spectral.edge_criticality(A)[0]
    assert top[0] == (2, 3) and top[1] == pytest.approx(1.0)
    S, T, cut = spectral.spectral_bisection(A)
    assert cut == pytest.approx(1.0)


# ---------------------------------------------------------------- homology
def test_circle_has_one_long_h1_bar():
    t = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    X = np.c_[np.cos(t), np.sin(t)]
    dg = homology.persistence(homology.pairwise_distances(X))
    h1 = sorted(dg.dim(1), key=lambda b: -b.persistence)
    assert h1[0].persistence > 1.0
    assert all(b.persistence < 0.1 for b in h1[1:])
    assert sum(1 for b in dg.dim(0) if b.death == float("inf")) == 1


def test_triangle_has_no_persistent_loop():
    A = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], float)
    dg = homology.persistence(homology.graph_distances(A))
    assert dg.dim(1) == []


def test_cycle_graph_representative():
    n = 6
    A = np.zeros((n, n))
    for i in range(n):
        A[i, (i + 1) % n] = A[(i + 1) % n, i] = 1
    D = homology.graph_distances(A)
    dg = homology.persistence(D)
    bar = dg.dim(1)[0]
    assert bar.birth == 1 and bar.death == 2
    cyc = homology.representative_cycle(D, bar)
    assert sorted(cyc) == list(range(n))


# ---------------------------------------------------------------- sheaf
def _constant_sheaf(n, edges):
    F = sheaf.CellularSheaf([1] * n)
    for u, v in edges:
        F.add_edge(u, v, [[1]], [[1]])
    return F


def test_sheaf_cohomology_tree_vs_cycle():
    assert _constant_sheaf(4, [(0, 1), (1, 2), (2, 3)]).cohomology_dims() == (1, 0)
    assert _constant_sheaf(3, [(0, 1), (1, 2), (2, 0)]).cohomology_dims() == (1, 1)


def test_sheaf_laplacian_equals_graph_laplacian_for_constant_sheaf():
    edges = [(0, 1), (1, 2), (2, 0), (2, 3)]
    F = _constant_sheaf(4, edges)
    A = spectral.adjacency_from_edges(4, edges)
    assert np.allclose(F.laplacian(), spectral.laplacian(A))


def test_price_sheaf_detects_triangular_arbitrage():
    tokens = ["A", "B", "C"]
    fair = [sheaf.Quote("A", "B", 2.0), sheaf.Quote("B", "C", 3.0), sheaf.Quote("C", "A", 1 / 6)]
    s = sheaf.arbitrage_signal(tokens, fair)
    assert s.harmonic_norm < 1e-9 and s.best_cycle is None
    bad = [sheaf.Quote("A", "B", 2.0), sheaf.Quote("B", "C", 3.0), sheaf.Quote("C", "A", 1 / 5.7)]
    s = sheaf.arbitrage_signal(tokens, bad)
    assert s.harmonic_norm > 1e-3
    assert s.best_cycle_return == pytest.approx(6 / 5.7 - 1, rel=1e-6)


def test_diffusion_converges_to_global_section():
    F = _constant_sheaf(4, [(0, 1), (1, 2), (2, 3)])
    x = F.diffuse(np.array([1.0, 0, 0, 3.0]), alpha=0.2, steps=2000)
    assert np.allclose(x, 1.0, atol=1e-6)


def test_nontrivial_restriction_maps():
    # 2-dim stalks with a rotation on the cycle's closing edge -> twisted sheaf, H0 = 0
    th = 0.3
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    I = np.eye(2)
    F = sheaf.CellularSheaf([2, 2, 2])
    F.add_edge(0, 1, I, I)
    F.add_edge(1, 2, I, I)
    F.add_edge(2, 0, I, R)
    h0, h1 = F.cohomology_dims()
    assert h0 == 0 and h1 == 0


# ---------------------------------------------------------------- shapley
def test_shapley_glove_game():
    # player 0 has a left glove, players 1,2 right gloves; pair worth 1
    v = lambda S: 1.0 if 0 in S and (1 in S or 2 in S) else 0.0
    phi = shapley.shapley_exact(3, v)
    assert np.allclose(phi, [2 / 3, 1 / 6, 1 / 6])


def test_shapley_efficiency_and_mc_agreement():
    rng = np.random.default_rng(1)
    lps = [shapley.LiquidityProvider(f"lp{i}", rng.random(10) * 100) for i in range(6)]
    v = shapley.make_liquidity_game(lps)
    ex = shapley.shapley_exact(6, v)
    mc = shapley.shapley_monte_carlo(6, v, samples=4000)
    assert ex.sum() == pytest.approx(v(frozenset(range(6))))
    assert np.allclose(ex, mc, rtol=0.05)


def test_care_beats_fair_weather_capital():
    T = 20
    stress = np.arange(T) >= 15
    steady = shapley.LiquidityProvider("steady", np.full(T, 100.0))
    fair = shapley.LiquidityProvider("fair", np.where(stress, 0, 400 / 3))  # identical capital-time, absent in stress
    assert steady.liquidity.sum() == pytest.approx(fair.liquidity.sum())
    res = shapley.allocate_fees([steady, fair, shapley.LiquidityProvider("x", np.full(T, 50.0))], 100)
    assert res["steady"]["shapley_share"] > res["fair"]["shapley_share"]


# ---------------------------------------------------------------- amm
def test_swap_preserves_or_grows_k():
    p = amm.Pool("p", "A", "B", 1000, 2_000_000)
    k0 = p.k
    p.swap(10, True)
    p.swap(5000, False)
    assert p.k >= k0


def test_optimal_sandwich_respects_victim_min_out_and_profits():
    p = amm.Pool("p", "A", "B", 1000, 3_000_000)
    victim_in = 20.0
    min_out = p.quote(victim_in, True) * 0.98
    s = amm.optimal_sandwich(p, victim_in, min_out, True)
    assert s.victim_out_attacked >= min_out * (1 - 1e-9)
    assert s.attacker_profit > 0 and s.victim_loss > 0


def test_backrun_restores_price():
    p = amm.Pool("p", "A", "B", 1000, 3_000_000, fee=0.0)
    ref = p.price
    p.swap(30, True)
    amt, z, profit = amm.backrun_to_price(p, ref)
    p.swap(amt, z)
    assert p.price == pytest.approx(ref, rel=1e-9) and profit > 0


def test_implied_prices_recover_true_log_prices():
    p = {"A": 1.0, "B": 20.0, "C": 3000.0}
    toks = list(p)
    qs = [sheaf.Quote(a, b, p[a] / p[b]) for a in toks for b in toks if a != b]
    s = sheaf.arbitrage_signal(toks, qs)
    for t in toks:
        assert s.implied_log_prices[t] == pytest.approx(math.log(p[t] / p["A"]))
