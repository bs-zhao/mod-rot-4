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

## Iteration 1 — W6A full panel: screen, shortlist, blind search (2026-12-11)

Run `outputs/metric_lab/13_sobol_rotation/W6A` (seed 31, budget P). Caches: 30 models x {I-G, I-L} x {s9, s9_2}; Oracle O-L on all 30, O-G only on C1-C3(L) (bounded supports: NOT_APPLICABLE, 24 models). Decoder PCE validation relative error 2e-7 to 2.3e-2 (worst A1/A1L, Hermite D=4); Oracle local fits 1e-16 to 3e-5.

**Screen (development, 1629 metrics, shared Givens sweep 0..90 + 128 Haar probes).** Best strict-marginal counts out of 30:
O-L 26 (`F.pair[S.GL.COUPLING.S0c0.03|P03.SELF.soft.c0.01].l0.5`), I-G 17, I-L 18. Inferred sweeps are taken at Q R* and R* itself is imperfect on CR/A10/A11, so the inferred screen is only indicative.

**Shortlist** 157 metric x measure x frame configs (top-12 per inferred lane + family champions + oracle lane top-12).

**Blind search (interim lock on 28 models; C3/C3L k=6 still running at time of writing).**
Best single fixed config `S.COL.XCOUP.a0.5.S4 | G | s9_2` (column entropy of the X-modulation coupling): **14/28 pass**.
Union over all 157 configs: 22/28. Never passed by any config: A10L, A8, A8L, CR3, CR3L, CR4L.
Models that pass broadly: C1, C2, C1L, C2L, A2, A2L, A3, A3L, A6, A6L, A7, A9, A9L, A1/A1L (fewer).
Almost every failure is "objective prefers wrong" (loss at the found R below loss at R*).

**W6-05 diagnosis.**
1. Eval-only affine bridge (true eta composed with TRAIN least-squares T_std ~ V B + b, same I-L measure; map condition 1.06-1.33): the four top metrics still fail on CR3, CR3L, CR4, CR4L, A8, A8L, A10, A10L, A11, A11L; COUPLING+SELF is rescued on A7, A7L, CR5, CR5L. -> For A7/CR5 the blind failure is decoder response error (Gap 2 proper); for the others the true function itself, seen through a slightly non-orthogonal linear map, already defeats the metric.
2. Oracle global search on the true function in true coordinates (O-L, seed 131): the blind-best metric (column XCOUP entropy) has a non-axis global minimum on every hard model (ideal MCC .74-.91, L(identity) >> L(found)) -> it succeeds only where the function is near-linear. The oracle-best COUPLING+SELF is globally near-axis on CR4 (.999), A7 (1.0), A10 (.98), CR5 (.97), A8 (.97), but CR3 .845, A11 .888, and its relative margin L(identity) - L(found) is only ~1-4 %.
3. Conclusion of iteration 1: the obstruction is **weak structural margins**, not the optimiser: tiny relative differences between the true axes and nearby frames are flipped by mild non-orthogonality or decoder error.

**Iteration 2 hypothesis (W6B, pre-registered in W6B/hypothesis.md).** Rank metrics by worst-case "random rotation beats axes" rate on the oracle and inferred sweeps (`results/margin_screen.csv`). Soft-L0 (exp form, c=.01) of total pairwise/three-way latent interaction energy (UUT, UUUT, TOTAL) has oracle mean beat-rate .7-3.6 % and decoder 2-11 %. Registered Batch B fusions B.INT / B.INT2 / B.INT+CS (equal weight, undefined parts ignored).

## Iteration 2 — W6B result (interim lock on 28 models; C3/C3L running)

Run `W6B` (W6A caches copied unchanged, seed 31, budget P, 10 pre-registered candidates x {G, L} x {s9, s9_2}).
**Hypothesis rejected.** S.GL.UUT/UU2/UUUT.S1c0.01 pass 0/28; TOTAL/MAIN S1c0.01 2-4/28; B.INT 2-3/28; B.INT+CS.S1c0.01 | G | s9 11/28 (its success comes from the COUPLING+SELF component; below W6A's best 14/28).
Unlike W6A, most failures are L(found) >= L(R*): the exp soft-L0 with c=.01 saturates, so the global landscape is flat/ambiguous and the
local "random rotation rarely beats the axes" property measured near R* does not transfer to global blind search. Lesson: a margin
criterion must be global (oracle global search from Haar starts), not a local sweep + probe rate.

## Gap 1 global (W6A oracle global search, all 74 shortlisted metrics, O-L, seed 31; 28 models evaluated)

Oracle *practical* global recovery (ideal MCC >= .95 and ideal leak < .2 on TEST T, then transfer through R*) is at most **14/28**,
reached by several COUPLING + SELF fusions (e.g. `F.pair[P03.SELF.soft.c0.01|S.ROW.COUPLING.a0.5.S0c0.03].l0.75`: ideal MCC >= .95 on 22/28).
Failing even on the true function: CR3/CR3L (ideal .84), CR4/CR5(L) (MCC .97 but leak .24-.31), A1(L) (leak .22), A8(L) (leak .32),
A10(L) (.92), A11(L) (.89). For comparison, W5 (Hessian energies) had 35 metrics with 30/30 local Oracle Perfect and 7 metrics with
30/30 Oracle global practical recovery. **Within this registry and the fixed M02-LU measure (h = 0.5), finite-amplitude variance (Sobol/PCE)
structure is less axis-identifying on the true functions than the local Hessian structure; Gap 1 already fails globally for CR, A1, A8, A10, A11.**

## Final status of this session (W6A + W6B, full 30-model denominators, seed 31, budget P)

| Quantity | Lab 13 (Sobol / PCE, this session) | W5 (Hessian, Lab 12 pilot) |
|---|---:|---:|
| Best single fixed blind config | **14/30** `S.COL.XCOUP.a0.5.S4 \| G \| s9_2` | 18/30 (CTRL.RWGL / s9) |
| Union of all blind configs (post hoc, not a method) | 23/30 (157 configs) | 26/30 (75 configs) |
| Never recovered by any config | A8, A8L, A10L, C3L, CR3, CR3L, CR4L | A8L, A10, A10L, A11L |
| Best Oracle global practical recovery | 16/30 | 7 metrics at 30/30 |
| W6B (interaction-support family, pre-registered) | best 11/30 (B.INT+CS.S1c0.01 \| G \| s9) | — |

C3/C3L (k=6) fail with the best config (MCC .914/.935 vs supervised .971/.995, leak .53/.57).

**T0 (one fixed config 30/30 on the pilot) is not reached; T1 was therefore not attempted.** No result here is a success claim.

**Scientific conclusion so far.** (1) Gap 1 global: finite-amplitude variance structure (Sobol/PCE energies on a local box h = 0.5,
D = 3) is axis-identifying on the true function for the C family, A2, A3, A6, A7, A9, but not for CR3-5, A1, A8, A10, A11 (best 16/30),
whereas local Hessian energies reached 30/30 in W5. (2) Where the truth does prefer the axes (COUPLING + SELF), the relative margin is
1-4 %, and a mildly non-orthogonal encoder map (condition 1.1-1.3, eval-only bridge) or decoder error flips it (Gap 2). (3) The metric
that does best blind succeeds only where the function is near-linear; its true-function optimum is off-axis on all hard models.
(4) Selecting by local "random rotation rarely beats the axes" rates (W6B) does not predict global blind behaviour.

**Not done (remaining protocol items, with reason).** M03/M04/M05 measures, E04 tensor X basis and UX2 independent-column ANOVA, E05 D0/D1
proxies and finite contrasts, Oracle G-measure surrogate extension, D-fidelity independent ranking, multi-seed W6-06 (not reached because T0 failed).

**Next batch (evidence-driven, Batch C/D).** Margin must be measured globally: rank candidates by Oracle *global* search success (`results/oracle_global_recovery.csv`)
and by the relative gap L(found) - L(identity) normalised by Haar spread; test larger local radius h_target = 1 and degree 4 for the Oracle/inferred
local measure (the Hessian limit h -> 0 worked in W5, so check whether variance structure loses identifiability as h grows or shrinks);
add derivative-free finite-contrast self/mixed blocks (E05) which are the finite-h analogue of the successful UX/UU Hessian blocks.

Resume commands:

    python metric_lab/13_sobol_rotation/run.py cache --run-id W6C --arm I        # after editing CONFIG (new run-id)
    ./metric_lab/13_sobol_rotation/run_all.sh W6C screen 3
