"""H5: ZCA-whiten Z on TRAIN subjects (blind), then the frozen configurations.  python whiten.py toy:beta ... -> results_whiten.csv"""
from recover import *
def zca(Z, tr): m = Z[tr].mean(0); w, v = np.linalg.eigh(np.cov(Z[tr].T)); return (Z - m) @ (v / np.sqrt(w)) @ v.T
if __name__ == "__main__":
    f = LAB / "results_whiten.csv"
    for a in sys.argv[1:]:
        toy, beta = a.split(":"); r = next(r for r in runs(toy) if abs(r[0] - float(beta)) < 1e-9 and r[1] == 1); z = np.load(r[2]); Z = z["z"].astype(float); tr, te = z["train_ids"], z["test_ids"]; T = truth(toy); W = zca(Z, tr); out, V, _ = blind(toy, W); rows = []
        C = np.corrcoef(Z[tr].T) - np.eye(Z.shape[1]); U, _, _ = oriented(T, W, tr); cr = np.mean([q["cross"] for q in decompose(T, U, tr, te)[0]])
        for n, m in CFG.items(): rows.append(dict(toy=toy, beta=r[0], config=n, zcorr=np.abs(C).max(), cross=cr, **score(toy, V, out[m][0], T, tr, te)[0]))
        d = pd.DataFrame(rows); d.to_csv(f, mode="a", header=not f.is_file(), index=False, float_format="%.5f"); print(d.round(3).to_string(header=False), flush=True)
