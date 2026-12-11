# Lab 13 experiment log (append-only; failures are never overwritten)

The protocol is `README.md` (unchanged). This log records what was actually implemented, run and found.

## Iteration 0 — W6-00 implementation and acceptance (2026-12-11)

**Implemented** (`sobolrot/`, `run.py`, `run_all.sh`, `collect.py`, `tests/`):

| Piece | Status |
|---|---|
| E02 Hermite PCE (M01-G) with exact rotation by least-squares re-expansion on a fixed point set | done; per-degree energy invariant to 1e-8, prediction f_R(u)=f(uR) exact, R^-1 recovers C |
| E03 local Legendre PCE (M02-LU), base fit on circumscribed ball, re-expanded on the rotated unit cube | done; exact, not energy-invariant (as required) |
| E01 direct pick-freeze (joint 2k-dim scrambled Sobol A/B, Mobius inversion, Jansen totals) | done; used for estimator agreement (orders 1-2) at identity |
| Feature API (section 5) | MAIN, TOTAL, UU2, UUT, UUU3, UUUT, FULL, ORDER, PCEDEG, LIN, NLM, SELF, MLIN, NONMLIN, MIX, POWPAIR, PROFILE, conditional CMAIN/CTOTAL/CUU2/CUUT/CFULL, MALL/XALL, MMAIN/XMAIN, MODROLE, COUPLING (latent x blind X-row basis: constant + centred linear + centred squares, orthonormal over the panel), partition blocks, signed linear coefficient functions |
| Metric registry | 1629 IDs: 550 global scalar, 540 row/col, 72 block fusions, ORDER/P03-P13/C05/C09/C10/C12, 273 F-pair (14 cores x 3 lambda), 18 F-multi, 9 adaptive, 98 Fz (fixed 64-Haar calibration) |
| Truth firewall | blind stages install an open() audit hook and refuse if eval_only/oracle/model_specs modules are loaded |
| Not implemented in iteration 0 | UX2/UXT (independent-column X ANOVA), M03/M04/M05, E04 tensor X basis, E05 D0/D1 proxies and finite contrasts, multi-seed C/D validation |

**Fixed measurement configuration** (identical for all 30 models): M01-G Hermite D=4, sigma = pooled TRAIN SD of V (scale 1), centre = TRAIN mean; M02-LU Legendre D=3, 16 TRAIN-subject anchors, decoder h = 0.5 pooled SD, Oracle h = min(0.5, 0.95 d(a)/sqrt(k)) in TRAIN-standardised T; X panel 32 complete TRAIN rows (random design) or 128 pre-randomised bank rows; fit 8P points, validation 2P points; ridge 1e-8 (relative).

**Acceptance**: `python -m unittest discover -s tests` 8/8 pass. Smoke (A3, A7, C1, CR3): decoder PCE validation relative error 1e-6 to 1.6e-2; Oracle port check passes; direct vs PCE pure/total Sobol differ by <= 1.6% of variance.
