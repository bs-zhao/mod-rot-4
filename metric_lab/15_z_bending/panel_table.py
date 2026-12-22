"""Per-model table (frozen blind algorithm on the current Z, raw vs ZCA-whitened) and the 16 models that already have a Z at the uniform beta.  Reads the CSVs only.  python panel_table.py"""
import pandas as pd; from bend import *
r, w = pd.read_csv(LAB / "results_recovery.csv"), pd.read_csv(LAB / "results_whiten.csv"); r = r[r.repeat == 1]
def get(d, toy, beta, c): q = d[(d.toy == toy) & ((d.beta - beta).abs() < 6e-6) & (d.config == c)]; assert len(q) == 1, (toy, beta, c, len(q)); return q.iloc[0]
cell = lambda q: f"{q.MCC:.3f} / {q.leak:.2f} {'✓' if q.passed else '✗'}"
A, B = "resp+0.3ZI", "resp"; n = np.zeros(4, int); main = {t: main_run(t)[0] for t in PANEL}
print("| 模型 | β | 跨轴弯曲 | 监督 MCC | 响应+0.3ZI 原 Z | 白化后 | 只用响应 原 Z | 白化后 |\n|---|---:|---:|---:|---|---|---|---|")
for t in PANEL:
    q = [get(d, t, main[t], c) for c in (A, B) for d in (r, w)]; n += [bool(x.passed) for x in q]; print(f"| {t} | {main[t]:g} | {q[0].cross:.1%} | {q[0].supervised_MCC:.3f} | " + " | ".join(map(cell, q)) + " |")
print("| **通过** | | | | " + " | ".join(f"**{x}/30**" for x in n) + " |\n")
print("| 模型 | 现用 β → 统一 β | 跨轴弯曲 | 现用 Z | 统一 β + 白化 |\n|---|---|---|---|---|"); m = np.zeros(2, int); k = 0
for t in PANEL:
    b = .0003 if t.endswith("L") else .0005
    if not any(abs(x - b) < 1e-9 and i == 1 for x, i, _ in runs(t)): continue
    o, v = get(r, t, main[t], A), get(w, t, b, A); m += [bool(o.passed), bool(v.passed)]; k += 1; print(f"| {t} | {main[t]:g} → {b:g} | {o.cross:.1%} → {v.cross:.1%} | {cell(o)} | {cell(v)} |")
print(f"| **通过** | | | **{m[0]}/{k}** | **{m[1]}/{k}** |")
