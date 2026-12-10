"""results/recovery.csv + runs.csv -> results/summary.csv and the table block of README.md (between the table markers)."""
from pathlib import Path
import pandas as pd

LAB = Path(__file__).resolve().parent
d = pd.read_csv(LAB / "results" / "recovery.csv")
runs = pd.read_csv(LAB / "results" / "runs.csv")
rows = []
for _, r in runs.iterrows():
    for v in ("s9", "s9_2"):
        g = d[(d.toy == r.toy) & (d.variant == v)]
        locked = g[g.batch == "CONF-A"]
        dep = locked[locked.deploy_D].iloc[0]
        q01 = g[(g.batch == "CONF-A-CTRL") & g.cid.str.startswith("RW")]
        e02 = g[g.cid.str.startswith("MX")]
        rows.append(dict(toy=r.toy, k=r.k, p=r.p, variant=v, leak_threshold=r.leak_threshold,
                         locked_runs_pass=int(locked.pass_lab05.sum()), locked_runs=len(locked),
                         deploy_pass=bool(dep.pass_lab05), deploy_MCC=dep.MCC, supervised_MCC=dep.supervised_MCC,
                         deploy_leak_max=dep.leak_max, locked_pass_leak20=int(locked.pass_leak20.sum()),
                         locked_pass_leak30=int(locked.pass_leak30.sum()), W3_Q01_pass=int(q01.pass_lab05.sum()),
                         E02_pass=int(e02.pass_lab05.sum()),
                         E02_undefined=int((e02.category == "undefined objective").sum()),
                         locked_category="; ".join(sorted(locked.category.unique()))))
s = pd.DataFrame(rows)
s.to_csv(LAB / "results" / "summary.csv", index=False)

table = ["| 模型 | dim Z / dim X | 锁定规则通过次数 | 单一结果 | MCC（监督参照） | 最大串轴 / 阈值 | W3-Q01 | E02 |",
         "|---|---|---:|---|---|---|---:|---:|"]
for _, x in s[s.variant == "s9"].iterrows():
    e02 = "无定义" if x.E02_undefined else f"{x.E02_pass}/9"
    table.append(f"| {x.toy} | {x.k} / {x.p} | {x.locked_runs_pass}/9 | {'通过' if x.deploy_pass else '未过'} | "
                 f"{x.deploy_MCC:.3f}（{x.supervised_MCC:.3f}） | {x.deploy_leak_max:.3f} / {x.leak_threshold:.1f} | "
                 f"{x.W3_Q01_pass}/9 | {e02} |")
readme = LAB / "README.md"
text = readme.read_text(encoding="utf-8")
head, rest = text.split("<!-- table -->\n", 1)
_, tail = rest.split("<!-- /table -->", 1)
readme.write_text(head + "<!-- table -->\n" + "\n".join(table) + "\n<!-- /table -->" + tail, encoding="utf-8")
for v in ("s9", "s9_2"):
    g = s[s.variant == v]
    print(v, "locked all-9:", int((g.locked_runs_pass == 9).sum()), "deploy:", int(g.deploy_pass.sum()),
          "W3-Q01:", int((g.W3_Q01_pass == 9).sum()), "E02:", int((g.E02_pass == 9).sum()), "of", len(g))
