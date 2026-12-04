import numpy as np

from topo_risk.amm import Pool
from topo_risk.mempool import SyntheticMempool, Tx
from topo_risk.mev import MEVDetector, loop_candidates, evaluate
from topo_risk.rescue import rescue
from topo_risk.network import demo_network
from topo_risk.engine import Engine, EngineConfig


def _tx(h, s, z, amt, i, label="user", gas=1.0, min_out=1.0):
    return Tx(h, s, "P", z, amt, min_out, 0, i, gas, label)


def test_sandwich_forms_h1_loop_and_is_classified():
    txs = [_tx("a", "u1", True, 1, 0), _tx("f", "bot", True, 50, 1, "front", 2.0, 0.0),
           _tx("v", "vic", True, 20, 2, "victim"), _tx("b", "bot", False, 1e5, 3, "back", 0.9, 0.0),
           _tx("c", "u2", False, 1, 4)]
    cands = loop_candidates(txs)
    assert len(cands) == 1 and cands[0].address == "bot" and cands[0].persistence >= 1
    alerts = MEVDetector().scan_block(txs)
    assert len(alerts) == 1 and alerts[0].victim.hash == "v"


def test_benign_round_trip_not_flagged():
    txs = [_tx("r1", "u1", True, 10, 0, "roundtrip"), _tx("m", "u2", False, 5, 1),
           _tx("r2", "u1", False, 1e4, 2, "roundtrip")]
    assert loop_candidates(txs)          # structurally a loop...
    assert MEVDetector().scan_block(txs) == []   # ...but not predatory


def test_detector_quality_on_synthetic_stream():
    pools = {n: p for n, (c, p) in demo_network(0).pools.items() if c == "eth"}
    mp = SyntheticMempool(pools, seed=3, sandwich_rate=0.25)
    det = MEVDetector()
    tp = fp = fn = 0
    for b in range(15):
        txs = mp.block(b)
        ev = evaluate(det.scan_block(txs), txs)
        tp, fp, fn = tp + ev["tp"], fp + ev["fp"], fn + ev["fn"]
        mp.apply(txs)
    assert tp > 10
    assert tp / (tp + fp) > 0.9 and tp / (tp + fn) > 0.9


def test_rescue_accounting():
    p = Pool("P", "A", "B", 1000, 3_000_000)
    from topo_risk.amm import optimal_sandwich
    vin = 15.0
    mo = p.quote(vin, True) * 0.98
    s = optimal_sandwich(p, vin, mo, True)
    txs = [_tx("f", "bot", True, s.front_in, 0, "front", 2, 0.0), _tx("v", "vic", True, vin, 1, "victim", min_out=mo),
           _tx("b", "bot", False, 1.0, 2, "back", 0.9, 0.0)]
    txs = [Tx(t.hash, t.sender, "P", t.zero_for_one, t.amount_in, t.min_out, 0, t.index, t.gas_price, t.label) for t in txs]
    a = MEVDetector().scan_block(txs)[0]
    r = rescue(a, p, rebate_share=0.5)
    assert r.victim_saved > 0 and r.backrun_profit > 0
    assert abs(r.victim_rebate + r.treasury - r.backrun_profit) < 1e-9


def test_network_fragility_and_bridge_stress():
    net = demo_network(0)
    rep = net.fragility()
    assert rep.components == 1 and rep.lambda2 > 0
    deltas = [net.stress_bridge(i) for i in range(len(net.bridges))]
    assert min(deltas) < 0


def test_engine_end_to_end():
    s = Engine(EngineConfig(blocks=25, seed=1, epoch=10)).run()
    assert s["alerts"] > 0 and s["treasury"] > 0
    assert s["mean_precision"] > 0.85
    for ep in s["allocations"]:
        shares = [r["shapley_share"] for r in ep["allocation"].values()]
        assert abs(sum(shares) - 1) < 1e-6
    assert s["median_detect_ms"] < 12_000
