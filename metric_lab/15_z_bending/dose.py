"""How much bend does a failing model tolerate?  Uses T to build the latents: a diagnostic, never a blind result.  python dose.py out.csv toy:beta[:seed]
latents: line + lam * bend + rest (ZCA-whitened), plus lin (no bend, no rest) and T (hidden by a random rotation)"""
from whiten import *
dst, a = sys.argv[1:3]; toy, beta, *sd = a.split(":"); sd = int(sd[0]) if sd else 31; p = next(p for b, r, p in runs(toy) if abs(b - float(beta)) < 1e-9 and r == 1); z = np.load(p); Z = z["z"].astype(float); tr, te = z["train_ids"], z["test_ids"]; T = truth(toy)
U, t, R = oriented(T, zca(Z, tr), tr); _, line, full = decompose(T, U, tr, te); Q = search.haar(T.shape[1], 1, 999)[0]; rec = []
L = {f"{l:g}": (line + l * (full - line) + U - full) @ R for l in (1, .75, .5, .25, 0)}; L["lin"] = line @ R; L["T"] = t @ Q.T
for s, X in L.items():
    X = zca(X, tr) if s != "T" else X; u, _, _ = oriented(T, X, tr); cross = np.mean([q["cross"] for q in decompose(T, u, tr, te)[0]]); out, V, _ = blind(toy, X, sd)
    for n, m in CFG.items(): q, Rs = score(toy, V, out[m][0], T, tr, te); B = out[m][2]; rec.append(dict(toy=toy, beta=float(beta), seed=sd, step=s, config=n, cross=cross, **q, dL=out[m][1] - float(B.eval(m, B.F(Rs[None]))[0])))
pd.DataFrame(rec).to_csv(dst, index=False, float_format="%.5f")
