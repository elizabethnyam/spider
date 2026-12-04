# Topological Risk Engine — simulation report

Blocks: 60 · seed 7

## Phase 2.1 / 3 — MEV detection and rescue

- Sandwich alerts: **144** (mean precision 0.942, recall 1.000)
- Victim value protected: **57,409.93** (USD)
- Back-run profit: 172,886.83; treasury after rebates: **86,443.42** USD
- Median detection latency: 44.3 ms per block (budget: 12,000 ms)
- Repeat predators (≥3 blocks): mevbot1, mevbot2, mevbot0, mevbot3

## Phase 2.2 — Sheaf H¹ mispricing

- H¹ spikes at blocks: [6, 8, 34]

## Spectral fragility

- λ₂ = 5.3790, normalized λ₂ = 0.2382, Kirchhoff index = 7.26
- Most load-bearing edges (w·R_eff):
  - SOLAR@sol — USDC@sol: 1.000
  - SOLAR@eth — USDC@eth: 0.739
  - SOLAR@arb — USDC@arb: 0.714
  - SOL@arb — USDC@arb: 0.714
  - SOLAR@arb — SOLAR@eth: 0.693

- Bridge failure stress (Δλ₂):
  - USDC:eth-sol: -2.4096
  - USDC:eth-arb: -2.0345
  - WETH:eth-arb: -1.2889
  - WETH:eth-sol: -0.8078
  - SOL:eth-sol: -0.6979
  - SOLAR:eth-arb: -0.6115

## Phase 4 — Shapley allocation

### Blocks 0–20 · fee pool 65,109.33

| LP | Shapley share | Pro-rata share | Care premium | Payout |
|---|---|---|---|---|
| whale_fund | 0.514 | 0.667 | -0.153 | 33,467.92 |
| solar_coop | 0.152 | 0.088 | +0.064 | 9,917.20 |
| keeper_dao | 0.059 | 0.022 | +0.037 | 3,850.27 |
| mercenary_farm | 0.128 | 0.147 | -0.019 | 8,309.75 |
| community_pool | 0.116 | 0.061 | +0.054 | 7,525.29 |
| retail_lp | 0.031 | 0.015 | +0.017 | 2,038.92 |

### Blocks 20–40 · fee pool 8,606.12

| LP | Shapley share | Pro-rata share | Care premium | Payout |
|---|---|---|---|---|
| whale_fund | 0.417 | 0.609 | -0.193 | 3,585.03 |
| solar_coop | 0.210 | 0.127 | +0.083 | 1,810.73 |
| keeper_dao | 0.081 | 0.032 | +0.049 | 693.73 |
| mercenary_farm | 0.098 | 0.127 | -0.030 | 839.85 |
| community_pool | 0.153 | 0.083 | +0.069 | 1,312.62 |
| retail_lp | 0.042 | 0.021 | +0.021 | 364.15 |

### Blocks 40–60 · fee pool 12,727.97

| LP | Shapley share | Pro-rata share | Care premium | Payout |
|---|---|---|---|---|
| whale_fund | 0.000 | 0.000 | +0.000 | 0.00 |
| solar_coop | 0.360 | 0.326 | +0.035 | 4,586.49 |
| keeper_dao | 0.137 | 0.081 | +0.056 | 1,746.30 |
| mercenary_farm | 0.171 | 0.326 | -0.154 | 2,180.96 |
| community_pool | 0.259 | 0.213 | +0.047 | 3,300.83 |
| retail_lp | 0.072 | 0.054 | +0.017 | 913.38 |

![timeseries.png](timeseries.png)