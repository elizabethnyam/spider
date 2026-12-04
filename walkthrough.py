"""Walk through each mathematical layer on toy inputs, then run the full engine.

    python examples/walkthrough.py
"""
import numpy as np

from topo_risk import spectral, homology, sheaf, shapley
from topo_risk.mempool import Tx
from topo_risk.mev import time_expanded_graph, MEVDetector
from topo_risk.network import demo_network
from topo_risk.engine import Engine, EngineConfig

print("── 1. Spectral: two clusters joined by a thin bridge")
edges = [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5), (2, 3)]
A = spectral.adjacency_from_edges(6, edges, [1, 1, 1, 1, 1, 1, 0.1])
r = spectral.fragility_report(A)
print(f"   λ2={r.lambda2:.4f}  partition={r.partition[:2]}  top edge={r.critical_edges[0]}")

print("── 2. Persistent homology: a sandwich in the time-expanded graph")
txs = [Tx("f", "bot", "P", True, 50, 0, 0, 0, 2.0, "front"),
       Tx("v", "alice", "P", True, 20, 1, 0, 1, 1.0, "victim"),
       Tx("b", "bot", "P", False, 9e4, 0, 0, 2, 0.9, "back")]
Atx, meta, _ = time_expanded_graph(txs)
dg = homology.persistence(homology.graph_distances(Atx, weight_as_length=False))
for bar in dg.dim(1):
    cyc = homology.representative_cycle(homology.graph_distances(Atx, False), bar)
    print(f"   H1 bar [{bar.birth}, {bar.death})  loop = {[meta[v] for v in cyc]}")
print("   alerts:", [(a.attacker, a.victim.sender) for a in MEVDetector().scan_block(txs)])

print("── 3. Sheaf cohomology: triangular mispricing")
q = [sheaf.Quote("ETH", "USDC", 3000), sheaf.Quote("USDC", "SOL", 1 / 150), sheaf.Quote("SOL", "ETH", 1 / 19.5)]
s = sheaf.arbitrage_signal(["ETH", "USDC", "SOL"], q)
print(f"   dim H1={s.h1_dim}  ‖h‖={s.harmonic_norm:.4f}  cycle={s.best_cycle}  return={s.best_cycle_return:.4%}")

print("── 4. Shapley: steady vs fair-weather liquidity (equal capital·time)")
T = 20
stress = np.arange(T) >= 15
lps = [shapley.LiquidityProvider("steady", np.full(T, 100.0)),
       shapley.LiquidityProvider("fair_weather", np.where(stress, 0, 400 / 3)),
       shapley.LiquidityProvider("regen", np.full(T, 50.0), regenerative=True)]
for k, v in shapley.allocate_fees(lps, 1000).items():
    print(f"   {k:13s} shapley={v['shapley_share']:.3f} prorata={v['prorata_share']:.3f}")

print("── 5. Multi-chain network")
net = demo_network()
print(f"   λ2={net.fragility().lambda2:.3f}; worst bridge failure Δλ2="
      f"{min(net.stress_bridge(i) for i in range(len(net.bridges))):.3f}")

print("── 6. Full engine, 30 blocks")
out = Engine(EngineConfig(blocks=30, seed=11, epoch=15)).run()
print(f"   alerts={out['alerts']} precision={out['mean_precision']:.3f} recall={out['mean_recall']:.3f} "
      f"treasury=${out['treasury']:,.0f} H1 spikes={out['h1_spikes']}")
