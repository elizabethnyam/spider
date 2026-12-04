"""Command line entry point.

    python -m topo_risk.cli simulate --blocks 60 --seed 7 --out out/
    python -m topo_risk.cli fragility
    python -m topo_risk.cli arbitrage
"""
from __future__ import annotations

import argparse
import json

from .engine import Engine, EngineConfig
from .network import demo_network
from .report import write_report


def main(argv=None):
    ap = argparse.ArgumentParser(prog="topo-risk")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("simulate")
    s.add_argument("--blocks", type=int, default=60)
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--tx", type=int, default=40)
    s.add_argument("--sandwich-rate", type=float, default=0.15)
    s.add_argument("--epoch", type=int, default=20)
    s.add_argument("--out", default="out")
    s.add_argument("-v", "--verbose", action="store_true")
    sub.add_parser("fragility")
    sub.add_parser("arbitrage")
    a = ap.parse_args(argv)

    if a.cmd == "simulate":
        cfg = EngineConfig(blocks=a.blocks, seed=a.seed, tx_per_block=a.tx,
                           sandwich_rate=a.sandwich_rate, epoch=a.epoch)
        summary = Engine(cfg).run(verbose=a.verbose)
        path = write_report(summary, a.out)
        print(f"\nalerts={summary['alerts']} precision={summary['mean_precision']:.3f} "
              f"recall={summary['mean_recall']:.3f} treasury={summary['treasury']:,.2f} "
              f"h1_spikes={summary['h1_spikes']}\nreport: {path}")
    elif a.cmd == "fragility":
        r = demo_network().fragility()
        print(json.dumps({"lambda2": r.lambda2, "lambda2_normalized": r.lambda2_normalized,
                          "components": r.components, "critical_edges": r.critical_edges}, indent=2))
    elif a.cmd == "arbitrage":
        s = demo_network().arbitrage()
        print(json.dumps(s.__dict__, indent=2, default=str))


if __name__ == "__main__":
    main()
