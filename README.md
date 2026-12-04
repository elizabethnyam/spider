# Topological Risk Engine

Reference implementation of *Topological Risk Engines and Regenerative Finance*. It is pure NumPy/SciPy, with persistent homology written from scratch, and 24 tests pass. It is a **research and backtesting engine**: execution is simulated (`DryRunExecutor`), and nothing in it signs or broadcasts transactions.

```bash
pip install -e ".[viz,dev]"
pytest -q                                   # 24 tests
python examples/walkthrough.py              # each layer on toy inputs
topo-risk simulate --blocks 60 -v --out out # full pipeline -> out/report.md, summary.json, timeseries.png
topo-risk fragility | topo-risk arbitrage   # one-shot network diagnostics
```

## Paper → code map

| Paper | Module | What is computed |
|---|---|---|
| II.1 Spectral, L = D − A, λ₂ | `spectral.py` | L, L_norm, Fiedler pair, spectral bisection, effective resistance R_ab = (e_a−e_b)ᵀL⁺(e_a−e_b), edge criticality w·R ∈ [0,1], Kirchhoff index |
| II.2 Persistent homology | `homology.py` | Vietoris–Rips filtration, Z/2 column reduction → H₀/H₁ bars, H₁ representative cycles, graph metrics via Dijkstra |
| II.3 Sheaf cohomology, δ, L_F, Prop. 3.1 | `sheaf.py` | General `CellularSheaf` (any stalk dims and restriction maps), dim H⁰/H¹, Hodge split y = δx* + h, per-edge ‖h_e‖, sheaf diffusion, price sheaf, Bellman–Ford cycle, rolling H¹ z-score |
| II.4 Shapley | `shapley.py` | Exact (n ≤ 12) and antithetic Monte Carlo φ, care-weighted liquidity game, fee allocation with pro-rata comparison |
| Phase 1 Ingestion | `mempool.py`, `network.py` | `Tx`, `MempoolSource` protocol, synthetic mempool (sandwiches plus benign look-alikes), multi-chain pools and bridges |
| Phase 2.1 MEV (H₁) | `mev.py` | Time-expanded graph → H₁ loops → direction/gas classification, cross-block `LoopTracker`, precision/recall |
| Phase 2.2 Systemic (H¹) | `sheaf.H1SpikeMonitor`, `network.py` | ‖h‖/‖y‖ spikes, bridge-failure stress Δλ₂ |
| Phase 3 Rescue | `rescue.py`, `amm.py` | Victim placed first, back-run of its own impact, rebate/treasury split |
| Phase 4 Shapley yield | `engine.allocate` | Per-epoch treasury → LPs by φ |
| Orchestration | `engine.py`, `cli.py`, `report.py` | Block loop, epochs, Markdown/JSON/PNG report |

## Where the paper is made precise, or corrected

1. **The sandwich loop.** In a wallet → pool graph a sandwich is a star with no H₁. The loop exists in the time-expanded graph on nodes (addr, slot): (A,i)–(P,i)–…–(P,j)–(A,j)–(A,i). Its Rips bar on the graph metric is [1, ⌈(j−i+3)/3⌉). Persistence ≥ 1 means "an address straddled other trades in the same pool". Topology finds the structural candidates. The direction pattern read off the representative cycle (front ∥ victim, back reversed) separates sandwiches from benign round trips, which are also loops. On synthetic data: precision ≈ 0.94–0.97, recall 1.0, median ≈ 50 ms per block (the paper estimates 50 ms against a 12 s budget).
2. **"Persists > 3 blocks."** Sandwiches are atomic within one block, so a 3-block filter would miss all of them. Detection therefore flags at 1 block, and `LoopTracker(min_blocks=3)` applies the paper's rule to find *repeat predators*.
3. **Prop. 3.1.** H¹ = C¹/im δ is a property of the graph and sheaf. dim H¹ > 0 means conflict is *possible*, not that it is present. The live signal is the harmonic part h of the observed edge data y. For the constant price sheaf with y_e = −log r_e, h = 0 ⟺ no cycle arbitrage (before fees). Restriction maps are scaled by √liquidity, which gives weighted least squares (deep venues are trusted more) without changing cohomology.
4. **Shapley "forces" care only if v encodes it.** Here v(S) = Σ_t g(Σ_{i∈S} w_i L_i(t)) with concave g. Liquidity present when total depth is scarce (stress) has higher marginal value, and duration counts because the sum runs over t. `test_care_beats_fair_weather_capital` holds capital × time equal and the steady LP still out-earns the fair-weather one.
5. **Rescue.** Nobody can re-sign a victim's transaction. The feasible mechanism is order-flow protection: the victim goes first in a private bundle, then a back-run captures their price impact, split `rebate_share` to the victim and the rest to the treasury.

## Limitations / next steps

- `MempoolSource` needs a real adapter (pending-tx subscription plus router calldata decoding for Uniswap V2/V3 and Universal Router). V3 concentrated liquidity requires replacing `amm.Pool`.
- Rescue profits assume the reference price is the true external price, and gas is a flat input. A live system must also handle bundle competition, inclusion probability and reverts.
- Exact Rips is O(n³) in triangles. It is fine per pool per block; for large point clouds use the `fast` extra (`ripser`).
- The Shapley regenerative multiplier w (default 1.5) is a governance parameter, not a derived quantity.
