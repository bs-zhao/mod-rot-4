"""Run the frozen Lab 14 blind configurations on any saved latent of a toy.  blind() never sees T; score() is applied afterwards.
python recover.py <toy>:<beta>[:<repeat>] ...   appends to results_recovery.csv"""
import sys; from pathlib import Path; from bend import *
sys.path.insert(0, str(LAB.parent / "14_direct_matrix_rotation")); from directrot.io import Blind, paths; import run as R14; from directrot import metrics, x_basis, search; from directrot.eval_only.recovery import matched, THR
CFG = {"resp+0.3ZI": "FC[UX.RWGL|UU.GL.S0.03]+0.3ZI", "resp": "FC[UX.RWGL|UU.GL.S0.03]"}


def blind(toy, Z, seed=31):
    bl = Blind(paths()[1] / f"frozen_inputs/blind/{toy}.npz"); assert Z.shape[0] == len(bl.Z); bl.Z, bl.k = Z, Z.shape[1]; xb = x_basis.XBasis(bl.X[np.isin(bl.sid, np.where(np.isin(bl.ids, bl.train))[0])])
    S, info = R14.make_state(bl, xb, None, "trial|glm3", "s9_2", seed, bl.train, True, na=4096); A = metrics.adaptive_registry()
    B = metrics.Bound({m: A[m] for m in CFG.values()}, lambda R, need=None: R14_features(S, R, need), float(S["curv"]), search.haar(bl.k, 200, 4), S); r = search.run(B, bl.k, seed, "P"); c, s = bl.frame("s9_2"); return {str(m): (r["R"][i, 0], float(r["f"][i, 0]), B) for i, m in enumerate(r["ids"])}, (Z - c) / s, info


def R14_features(S, R, need): from directrot import tensor; return tensor.features(S, R, need)


def score(toy, V, R, T, tr, te):
    t = (T - T[tr].mean(0)) / T[tr].std(0); v = V - V[tr].mean(0); a, _, b = np.linalg.svd(t[tr].T @ v[tr]); Rs = a @ b; q, s = matched(T[te], v[te] @ R.T), matched(T[te], v[te] @ Rs.T)
    return dict(MCC=q["MCC"], leak=q["leak"], supervised_MCC=s["MCC"], supervised_leak=s["leak"], passed=bool(q["MCC"] >= s["MCC"] - .05 and q["leak"] < THR(toy))), Rs


if __name__ == "__main__":
    f = LAB / "results_recovery.csv"
    for a in sys.argv[1:]:
        toy, beta, *rep = a.split(":"); beta, rep = float(beta), int(rep[0]) if rep else 1; p = next(p for b, r, p in runs(toy) if abs(b - beta) < 1e-9 and r == rep); z = np.load(p); Z = z["z"].astype(float); out, V, info = blind(toy, Z)
        T = truth(toy); tr, te = z["train_ids"], z["test_ids"]; U, _, _ = oriented(T, Z, tr); cross = np.mean([r["cross"] for r in decompose(T, U, tr, te)[0]]); rows = []
        for n, m in CFG.items():
            R, l, B = out[m]; s, Rs = score(toy, V, R, T, tr, te); rows.append(dict(toy=toy, beta=beta, repeat=rep, config=n, cross=cross, **s, dL=l - float(B.eval(m, B.F(Rs[None]))[0]), lam=info.get("lam")))
        d = pd.DataFrame(rows); d.to_csv(f, mode="a", header=not f.is_file(), index=False, float_format="%.5f"); print(d.round(3).to_string(header=a == sys.argv[1]), flush=True)
