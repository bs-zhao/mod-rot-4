W6D registered 2026-12-12 before any W6D rotation was computed.
Stage 1 (EVALUATION ONLY, uses T): where does the decoder's curvature error come from?  Frame s9, h05, seed 31, the W6C bridge anchors and boxes.
Reference = true function through the TRAIN affine map Z -> T.  Compared at R*: latent curvature block DD (misallocated share), DX.
  dec     frozen decoder
  d0star  decoder corrected by the NOISE-FREE expectation of every TRAIN trial (what unlimited trials would give the D0 route): E[f(T)|Z]
  d0      decoder corrected by the observed Y (blind estimator)
  warp    true function through a CUBIC map Z -> T (bent encoder coordinates)
H4 training error: d0star is close to the reference.  Rule: median misallocation of d0star over the 18 curved models < half the decoder's.
H5 bent coordinates / posterior averaging: d0star stays close to the decoder; data support the decoder's curvature, so correcting it cannot help.
Also searched on d0star and warp (evaluation only): T.DX.RWGL+curv*self and T.DX.RWGL+curv*mixed -> ceiling of the D0 route.
Stage 2 (blind): decoder corrected by observed Y, full search on all 30 models whatever stage 1 says.  If H5 holds, a blind block that removes the
part of curvature explained by a coordinate bend is registered separately, before its rotations are computed.
Stage 3: best configs unchanged on fresh seeds 73 and 101.  T0 = 30/30 for one fixed config.

Stage 2 registration (2026-12-12, after stage 1 = H5, before any stage-2 rotation): `run_contrast.py blind --correct d0`, all 36 registered metrics, scales h05 and h10,
frame s9 (the W6C winners), all 30 models, integration 31 / search 31.  Expected: no better than about 16/30.  The reliability weight from D0/D1 agreement is
dropped: stage 1 shows both agree with each other and not with the affine reference, so agreement carries no information about the bend.

Stage 3 registration (2026-12-13, after stage 2, before any seed 73/101 rotation of W6D): configs unchanged, frame s9, h05 and h10, integration/search seeds 73/73 and 101/101, all 30 models:
T.DX.RWGL (stage-2 best), T.DX.RWGL+curv*mixed, T.DX.RWGL+curv*self (W6C best).  Control: the same configs and seeds on the uncorrected decoder (run-id W6D_ref).
Primary: number of models passing on all three seeds, corrected vs uncorrected, T.DX.RWGL h10.  T0 still requires 30/30.
