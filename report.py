"""Render a simulation summary to a Markdown report + PNG figures."""
from __future__ import annotations

import json
from pathlib import Path


def write_report(summary: dict, out_dir: str | Path):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    figs = _figures(summary, out)
    s = summary
    lines = [
        "# Topological Risk Engine — simulation report", "",
        f"Blocks: {s['blocks']} · seed {s['config']['seed']}", "",
        "## Phase 2.1 / 3 — MEV detection and rescue", "",
        f"- Sandwich alerts: **{s['alerts']}** (mean precision {s['mean_precision']:.3f}, recall {s['mean_recall']:.3f})",
        f"- Victim value protected: **{s['victim_value_saved']:,.2f}** (USD)",
        f"- Back-run profit: {s['backrun_profit']:,.2f}; treasury after rebates: **{s["treasury"]:,.2f}** USD",
        f"- Median detection latency: {s['median_detect_ms']:.1f} ms per block (budget: 12,000 ms)",
        f"- Repeat predators (≥3 blocks): {', '.join(s['repeat_predators']) or 'none'}", "",
        "## Phase 2.2 — Sheaf H¹ mispricing", "",
        f"- H¹ spikes at blocks: {s['h1_spikes'] or 'none'}", "",
        "## Spectral fragility", "",
        f"- λ₂ = {s['fragility']['lambda2']:.4f}, normalized λ₂ = {s['fragility']['lambda2_normalized']:.4f}, "
        f"Kirchhoff index = {s['fragility']['kirchhoff']:.2f}",
        "- Most load-bearing edges (w·R_eff):",
    ]
    for (a, b), c in s["fragility"]["critical_edges"]:
        lines.append(f"  - {a} — {b}: {c:.3f}")
    lines += ["", "- Bridge failure stress (Δλ₂):"]
    for k, v in sorted(s["bridge_stress_delta_lambda2"].items(), key=lambda kv: kv[1]):
        lines.append(f"  - {k}: {v:+.4f}")
    lines += ["", "## Phase 4 — Shapley allocation", ""]
    for ep in s["allocations"]:
        a, b = ep["epoch"]
        lines += [f"### Blocks {a}–{b} · fee pool {ep['fee_pool']:,.2f}", "",
                  "| LP | Shapley share | Pro-rata share | Care premium | Payout |", "|---|---|---|---|---|"]
        for name, r in ep["allocation"].items():
            lines.append(f"| {name} | {r['shapley_share']:.3f} | {r['prorata_share']:.3f} | "
                         f"{r['care_premium']:+.3f} | {r['payout']:,.2f} |")
        lines.append("")
    for f in figs:
        lines.append(f"![{f}]({f})")
    (out / "report.md").write_text("\n".join(lines))
    return out / "report.md"


def _figures(s, out: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    pb = s["per_block"]
    b = [r["block"] for r in pb]
    fig, ax = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    ax[0].bar(b, [r["alerts"] for r in pb], color="#4a6fa5")
    ax[0].set_ylabel("sandwich alerts")
    ax[1].plot(b, [r["h1_ratio"] for r in pb], color="#c05746")
    for r in pb:
        if r["h1_spike"]:
            ax[1].axvline(r["block"], color="#c05746", alpha=0.25)
    ax[1].set_ylabel("‖h‖/‖y‖ (H¹)")
    ax[1].set_yscale("log")
    ax[2].plot(b, [r["lambda2"] for r in pb], color="#3a7d44")
    ax[2].set_ylabel("λ₂")
    ax[2].set_xlabel("block")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "timeseries.png", dpi=130)
    plt.close(fig)
    return ["timeseries.png"]
