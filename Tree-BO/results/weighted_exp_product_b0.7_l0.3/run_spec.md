# Run specification — mirrored_bimodal.py

Generated: 2026-07-13 23:17:15
Tag: (none — results/ directly)

## Sweep
- Seeds: 20 (formula: seed = s*17 + 3, s=0..19)
- Rounds per seed: 40
- Arms run: chain, branching-EI, branching-KG

## Kernel (PairwiseGP covar_module, baseline._make_covar_module)
- ScaleKernel(MaternKernel(nu=2.5, ard_num_dims=1))
- Priors/constraints: GPyTorch defaults (no custom priors)

## Arms
| arm | tau | kg_m |
|---|---|---|
| chain | inf | 0 |
| branching-EI | 2.0 | 0 |
| branching-KG | 2.0 | 3 |

## BacktrackPolicy
- warm_rounds: 3
- forced_rounds: 3
- commitment period after a jump: 6 rounds

## Global constants
- TRUST_RADIUS (baseline.py): 0.3
- WARMUP_ROUNDS (baseline.py): 5
- NOISE_SCALE (probit oracle std): 0.1
- bt_grid_n (backtrack EI/KG scoring grid): 256

## Per-edge weighting (weights.py / weighted_gp.py)
- ExpProductWeight{'beta': 0.7, 'ell_trust': 0.3}, sigma_e = 1.0 / w(e), applied at every GP refit

## Benchmark
- mirrored_forrester — piecewise mirrored Forrester (1-D, bimodal)
- SCALE_RIGHT: 0.97, peaks at x=0.3786 (global) and x=0.6214
- Bounds: [0, 1]^1

## Metrics config
- DELTA_MR (mode-recovery neighbourhood half-width): 0.05
- GRID_N (dense grid for Spearman / mode_recovery): 512
