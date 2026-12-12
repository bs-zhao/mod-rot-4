"""EVALUATION ONLY: W6C seed stability, bridge and matched-control tables."""
import glob, pandas as pd
R = __import__("pathlib").Path(__file__).resolve().parents[2] / "outputs/metric_lab/13_sobol_rotation/W6C/results"
ds = {s: pd.read_csv(R / f"blind_i{s}_s{s}.csv") for s in (31, 73, 101)}
t = pd.concat([d.assign(seed=s) for s, d in ds.items()]); t = t[t.variant.eq("s9") & t.metric.isin(["T.DX.RWGL+curv*mixed", "T.DX.RWGL+curv*self"])]
a = t.groupby(["metric", "measure", "toy"]).pass_lab05.sum().reset_index()
for (m, s), g in a.groupby(["metric", "measure"]):
    per = t[(t.metric == m) & (t.measure == s)].groupby("seed").pass_lab05.sum().to_dict()
    print(m, s, per, "all3:", (g.pass_lab05 == 3).sum(), "never:", list(g[g.pass_lab05 == 0].toy), "unstable:", list(g[g.pass_lab05.between(1, 2)].toy))
b = pd.concat(map(pd.read_csv, glob.glob(str(R / "bridge/*.csv")))); q = pd.concat(map(pd.read_csv, glob.glob(str(R / "bridge_matched/*.csv")))).set_index("toy")
for m in b.metric.unique():
    x = b[b.metric == m].pivot(index="toy", columns="kind", values="passed"); print(m, x.sum().to_dict(), "decoder, same anchors+boxes:", int(q["ok|" + m].sum()), "models", len(q), "| truth fails:", list(x.index[~x.affine]))
q["truth_ok"] = b[b.metric == "T.DX.RWGL+curv*self"].query("kind=='affine'").set_index("toy").passed; q["cond"] = b.groupby("toy").cond.first()
print(q.drop(columns=["ok|T.DX+DD.SL0m"]).rename(columns={"ok|T.DX.RWGL+curv*mixed": "dec_mixed", "ok|T.DX.RWGL+curv*self": "dec_self"}).round(2).to_string())
