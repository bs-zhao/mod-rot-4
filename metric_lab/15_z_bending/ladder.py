"""Diagnostic ladder for the frozen blind configuration (uses T to build the latents).  python ladder.py out.csv toy:beta:step,step ...
steps: T = true parameters, hidden by a random rotation;  Tn = T Gaussianised per axis;  lin = linear part of Z;  linn = linear part + residual noise;  smooth = E[Z|T];  Z"""
from recover import *; from scipy.stats import norm, rankdata
dst = sys.argv[1]; rec = []
for a in sys.argv[2:]:
    toy, beta, steps = a.split(":"); p = next(p for b, r, p in runs(toy) if abs(b - float(beta)) < 1e-9 and r == 1) if beta else main_run(toy)[2]
    z = np.load(p); Z = z["z"].astype(float); tr, te = z["train_ids"], z["test_ids"]; T = truth(toy); U, t, R = oriented(T, Z, tr); _, line, full = decompose(T, U, tr, te); Q = search.haar(T.shape[1], 1, 999)[0]
    L = dict(T=lambda: t @ Q.T, Tn=lambda: np.stack([norm.ppf((rankdata(c) - .5) / len(c)) for c in T.T], 1) @ Q.T, lin=lambda: line @ R, linn=lambda: (line + U - full) @ R, smooth=lambda: full @ R, Z=lambda: Z)
    for s in steps.split(","):
        out, V, info = blind(toy, L[s]())
        for n, m in CFG.items():
            q, Rs = score(toy, V, out[m][0], T, tr, te); B = out[m][2]; rec.append(dict(toy=toy, beta=beta, step=s, config=n, **q, dL=out[m][1] - float(B.eval(m, B.F(Rs[None]))[0])))
    pd.DataFrame(rec).to_csv(dst, index=False, float_format="%.5f"); print(pd.DataFrame(rec[-2 * len(steps.split(",")):]).round(3).to_string(header=False), flush=True)
