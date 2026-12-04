"""Block-time defensive router: the four phases of Paper Part III wired together.

    per block:  ingest mempool -> H1 loop detection -> rescue (simulated)
                -> update multi-chain prices -> sheaf H1 spike check
                -> spectral fragility
    per epoch:  Shapley allocation of treasury to LPs / maintainers
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
import math
import time
import numpy as np

from .amm import Pool
from .mempool import SyntheticMempool
from .mev import MEVDetector, LoopTracker, evaluate
from .network import LiquidityNetwork, demo_network
from .rescue import rescue
from .sheaf import H1SpikeMonitor
from .shapley import LiquidityProvider, allocate_fees


def set_price(pool: Pool, price: float):
    k = pool.k
    pool.r0 = math.sqrt(k / price)
    pool.r1 = math.sqrt(k * price)


@dataclass
class EngineConfig:
    blocks: int = 60
    seed: int = 7
    tx_per_block: int = 40
    sandwich_rate: float = 0.15
    shock_prob: float = 0.08          # P(idiosyncratic dislocation on some pool per block)
    shock_size: float = 0.02
    reversion: float = 0.35           # how fast incumbent arbs close dislocations
    rebate_share: float = 0.5
    regen_multiplier: float = 1.5
    h1_z: float = 3.0
    epoch: int = 20


@dataclass
class BlockReport:
    block: int
    n_tx: int
    alerts: int
    precision: float
    recall: float
    victim_saved: float
    backrun_profit: float
    treasury: float
    h1_ratio: float
    h1_z: float
    h1_spike: bool
    best_cycle: list | None
    best_cycle_return: float
    lambda2: float
    lambda2_norm: float
    detect_ms: float


@dataclass
class Engine:
    cfg: EngineConfig = field(default_factory=EngineConfig)

    def __post_init__(self):
        c = self.cfg
        self.rng = np.random.default_rng(c.seed)
        self.net: LiquidityNetwork = demo_network(c.seed)
        self.mev_pools = {n: p for n, (ch, p) in self.net.pools.items() if ch == "eth"}
        self.mempool = SyntheticMempool(self.mev_pools, tx_per_block=c.tx_per_block,
                                        sandwich_rate=c.sandwich_rate, seed=c.seed)
        self.detector = MEVDetector()
        self.tracker = LoopTracker()
        self.monitor = H1SpikeMonitor(z=c.h1_z)
        self.dev = {n: 0.0 for n in self.net.pools}           # idiosyncratic log deviations
        self.ref = {n: p.price for n, (_, p) in self.net.pools.items()}
        self.reports: list[BlockReport] = []
        self.rescues = []
        self.treasury = 0.0
        self.lp_series = self._init_lps()

    # ---------------------------------------------------------------- world
    def _init_lps(self):
        T = self.cfg.blocks
        t = np.arange(T)
        stress = ((t % 25) > 17).astype(float)    # recurring stress windows
        r = self.rng
        lps = [
            LiquidityProvider("whale_fund", 1e6 * (1 - 0.9 * stress) * (t < 0.6 * T)),
            LiquidityProvider("solar_coop", 1.2e5 * np.ones(T), regenerative=True),
            LiquidityProvider("keeper_dao", 3e4 * np.ones(T), maintenance=2e4),
            LiquidityProvider("mercenary_farm", 4e5 * (r.random(T) > 0.5) * (1 - stress)),
            LiquidityProvider("community_pool", 8e4 * (1 + 0.1 * np.sin(t / 5)), regenerative=True),
            LiquidityProvider("retail_lp", 2e4 * np.ones(T)),
        ]
        return lps

    def _evolve_prices(self):
        c = self.cfg
        common = {"WETH": self.rng.normal(0, 0.003), "SOL": self.rng.normal(0, 0.004), "SOLAR": 0.0}
        names = list(self.net.pools)
        for n in names:
            self.dev[n] *= (1 - c.reversion)
            self.dev[n] += self.rng.normal(0, 0.0003)
        if self.rng.random() < c.shock_prob:
            n = names[self.rng.integers(len(names))]
            self.dev[n] += self.rng.choice([-1, 1]) * c.shock_size * self.rng.uniform(0.5, 1.5)
        for n, (ch, p) in self.net.pools.items():
            g = common.get(p.token0, 0.0) - common.get(p.token1, 0.0)
            self.ref[n] *= math.exp(g)
            set_price(p, self.ref[n] * math.exp(self.dev[n]))

    @staticmethod
    def _usd(token: str, pools: dict) -> float:
        if token == "USDC":
            return 1.0
        for p in pools.values():
            if p.token0 == token and p.token1 == "USDC":
                return p.price
        return 1.0

    # ---------------------------------------------------------------- loop
    def step(self, b: int) -> BlockReport:
        c = self.cfg
        snapshot = {n: p.copy() for n, p in self.mev_pools.items()}
        txs = self.mempool.block(b)

        t0 = time.perf_counter()
        alerts = self.detector.scan_block(txs)
        dt = (time.perf_counter() - t0) * 1e3
        self.tracker.update(b, alerts)
        ev = evaluate(alerts, txs)

        saved = profit = treas = 0.0
        for a in alerts:
            pool = snapshot[a.pool]
            r = rescue(a, pool, reference_price=pool.price, rebate_share=c.rebate_share)
            self.rescues.append((b, r))
            usd = self._usd(pool.token1, snapshot)            # token1 -> USD
            saved += (r.victim_saved if a.victim.zero_for_one else r.victim_saved * pool.price) * usd
            profit += r.backrun_profit * usd
            treas += r.treasury * usd
        self.treasury += treas
        self.mempool.apply(txs)

        self._evolve_prices()
        arb = self.net.arbitrage()
        spike, z = self.monitor.update(arb.harmonic_ratio)
        frag = self.net.fragility()

        rep = BlockReport(b, len(txs), len(alerts), ev["precision"], ev["recall"], saved, profit, treas,
                          arb.harmonic_ratio, z, spike, arb.best_cycle, arb.best_cycle_return,
                          frag.lambda2, frag.lambda2_normalized, dt)
        self.reports.append(rep)
        return rep

    def allocate(self, start: int, end: int, fee_pool: float):
        lps = [LiquidityProvider(lp.name, lp.liquidity[start:end], lp.regenerative, lp.maintenance)
               for lp in self.lp_series]
        return allocate_fees(lps, fee_pool, self.cfg.regen_multiplier)

    def run(self, verbose: bool = False):
        allocations = []
        epoch_start, epoch_treasury = 0, 0.0
        for b in range(self.cfg.blocks):
            r = self.step(b)
            epoch_treasury += r.treasury
            if verbose:
                flag = " H1-SPIKE" if r.h1_spike else ""
                print(f"blk {b:3d} tx={r.n_tx:3d} alerts={r.alerts:2d} P={r.precision:.2f} R={r.recall:.2f} "
                      f"treasury+={r.treasury:9.2f} h1={r.h1_ratio:.2e} z={r.h1_z:5.1f} λ2={r.lambda2:.3f}{flag}")
            if (b + 1) % self.cfg.epoch == 0 or b == self.cfg.blocks - 1:
                allocations.append({"epoch": (epoch_start, b + 1), "fee_pool": epoch_treasury,
                                    "allocation": self.allocate(epoch_start, b + 1, epoch_treasury)})
                epoch_start, epoch_treasury = b + 1, 0.0
        return self.summary(allocations)

    def summary(self, allocations):
        R = self.reports
        tp = sum(1 for _ in R)
        frag = self.net.fragility()
        stress = {f"{br.token}:{br.chain_a}-{br.chain_b}": self.net.stress_bridge(i)
                  for i, br in enumerate(self.net.bridges)}
        return {
            "config": asdict(self.cfg),
            "blocks": tp,
            "alerts": int(sum(r.alerts for r in R)),
            "mean_precision": float(np.mean([r.precision for r in R])),
            "mean_recall": float(np.mean([r.recall for r in R])),
            "victim_value_saved": float(sum(r.victim_saved for r in R)),
            "backrun_profit": float(sum(r.backrun_profit for r in R)),
            "treasury": float(self.treasury),
            "h1_spikes": [r.block for r in R if r.h1_spike],
            "median_detect_ms": float(np.median([r.detect_ms for r in R])),
            "repeat_predators": self.tracker.repeat_predators(),
            "fragility": {"lambda2": frag.lambda2, "lambda2_normalized": frag.lambda2_normalized,
                          "kirchhoff": frag.kirchhoff_index, "critical_edges": frag.critical_edges},
            "bridge_stress_delta_lambda2": stress,
            "allocations": allocations,
            "per_block": [asdict(r) for r in R],
        }
