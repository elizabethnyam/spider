"""Multi-chain liquidity network (Paper Phase 1.2): pools on several chains plus
bridges, rendered as (a) a weighted graph for spectral fragility and (b) a
price sheaf whose H^1 component exposes cross-pool / cross-chain mispricing.
Includes a stress simulator for bridge failures and liquidity drains."""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from .amm import Pool
from .sheaf import Quote, arbitrage_signal
from .spectral import fragility_report


@dataclass
class Bridge:
    chain_a: str
    chain_b: str
    token: str
    liquidity: float
    fee: float = 0.001
    up: bool = True


@dataclass
class LiquidityNetwork:
    pools: dict = field(default_factory=dict)      # name -> (chain, Pool)
    bridges: list = field(default_factory=list)

    def add_pool(self, chain: str, pool: Pool):
        self.pools[pool.name] = (chain, pool)

    def nodes(self):
        s = set()
        for chain, p in self.pools.values():
            s.add(f"{p.token0}@{chain}")
            s.add(f"{p.token1}@{chain}")
        for b in self.bridges:
            s.add(f"{b.token}@{b.chain_a}")
            s.add(f"{b.token}@{b.chain_b}")
        return sorted(s)

    def quotes(self) -> list[Quote]:
        q = []
        for chain, p in self.pools.values():
            a, b = f"{p.token0}@{chain}", f"{p.token1}@{chain}"
            liq = 2 * np.sqrt(p.k)
            q.append(Quote(a, b, p.price, p.name, liq, p.fee))
            q.append(Quote(b, a, 1 / p.price, p.name, liq, p.fee))
        for br in self.bridges:
            if br.up:
                a, b = f"{br.token}@{br.chain_a}", f"{br.token}@{br.chain_b}"
                q.append(Quote(a, b, 1.0, "bridge", br.liquidity, br.fee))
                q.append(Quote(b, a, 1.0, "bridge", br.liquidity, br.fee))
        return q

    def adjacency(self):
        names = self.nodes()
        idx = {n: i for i, n in enumerate(names)}
        A = np.zeros((len(names), len(names)))
        for chain, p in self.pools.values():
            i, j = idx[f"{p.token0}@{chain}"], idx[f"{p.token1}@{chain}"]
            w = np.log1p(np.sqrt(p.k))
            A[i, j] += w
            A[j, i] += w
        for br in self.bridges:
            if br.up:
                i, j = idx[f"{br.token}@{br.chain_a}"], idx[f"{br.token}@{br.chain_b}"]
                w = np.log1p(br.liquidity)
                A[i, j] += w
                A[j, i] += w
        return A, names

    def fragility(self):
        A, names = self.adjacency()
        rep = fragility_report(A)
        rep.critical_edges = [((names[a], names[b]), c) for (a, b), c in rep.critical_edges]
        return rep

    def arbitrage(self):
        return arbitrage_signal(self.nodes(), self.quotes())

    def stress_bridge(self, i: int):
        """What-if: bridge i fails. Returns Δλ2 (negative = network more fragile)."""
        base = self.fragility().lambda2
        self.bridges[i].up = False
        after = self.fragility().lambda2
        self.bridges[i].up = True
        return after - base


def demo_network(seed: int = 0) -> LiquidityNetwork:
    rng = np.random.default_rng(seed)
    net = LiquidityNetwork()
    eth_px = 3000.0
    sol_px = 150.0
    for chain, scale in (("eth", 1.0), ("arb", 0.4), ("sol", 0.3)):
        j = lambda: 1 + rng.normal(0, 0.001)
        net.add_pool(chain, Pool(f"WETH/USDC@{chain}", "WETH", "USDC", 1000 * scale, 1000 * scale * eth_px * j()))
        net.add_pool(chain, Pool(f"SOL/USDC@{chain}", "SOL", "USDC", 20000 * scale, 20000 * scale * sol_px * j()))
        net.add_pool(chain, Pool(f"WETH/SOL@{chain}", "WETH", "SOL", 500 * scale, 500 * scale * eth_px / sol_px * j()))
        net.add_pool(chain, Pool(f"SOLAR/USDC@{chain}", "SOLAR", "USDC", 50000 * scale, 50000 * scale * 1.0 * j(),
                                 regenerative=True))
    for tok in ("USDC", "WETH"):
        net.bridges.append(Bridge("eth", "arb", tok, 5e6 if tok == "USDC" else 2e3))
        net.bridges.append(Bridge("eth", "sol", tok, 2e6 if tok == "USDC" else 8e2))
    net.bridges.append(Bridge("eth", "sol", "SOL", 1e4))
    net.bridges.append(Bridge("eth", "arb", "SOLAR", 1e4))
    return net
