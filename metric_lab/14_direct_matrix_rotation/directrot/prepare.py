"""Independent export (own process).  Reads the frozen payloads' whitelisted arrays only; writes physically separate blind / TEST / eval files."""
import json, time
import numpy as np, pandas as pd
from .io import *
A_SERIES = lambda t: t.startswith("A")


def sources(src, toy):
    b, e = (("11_a_series_w4/A18r1/payload", "11_a_series_w4/A18r1/eval_only") if A_SERIES(toy) else ("08_wave4_2_second_wave/W2r1/blind_payload", "08_wave4_2_second_wave/W2r1/eval_only"))
    return src / "metric_lab" / b / f"{toy}.npz", src / "metric_lab" / e / f"{toy}.npz"


def run(src, out, toys):
    fz = out / "frozen_inputs"; rows = []
    for toy in toys:
        fb, fe = sources(src, toy); dst = fz / "blind" / f"{toy}.npz"
        for f in (fb, fe):
            if not f.is_file(): raise FileNotFoundError(f"{toy}: frozen file missing: {f} (do not retrain; re-export from S1/S5)")
        with np.load(fb, allow_pickle=False) as a:
            if set(a.files) & {"T", "parameters", "R_star", "eta"}: raise ValueError("truth-bearing payload")
            m = json.loads(str(a["meta"])); kind, hashes = m["cls"], m["hashes"]; del m
            Z, X, Y, sid, cnt, st = (a[q] for q in ("z", "x", "y", "subject_index", "counts", "starts")); tr, va, te = (np.sort(a["split_" + q]) for q in ("train", "validation", "test"))
            bank = a["fixed_bank"] if "fixed_bank" in a.files else None
        N, M = len(Z), len(X); ok = {}
        ok["shapes"] = len(Y) == M == cnt.sum() == len(sid) and len(cnt) == len(st) == N; ok["starts"] = bool(np.array_equal(np.sort(st), np.r_[0, np.cumsum(cnt[np.argsort(st)])[:-1]]))
        ok["sid"] = bool(np.array_equal(sid[st], sid[st + cnt - 1]) and len(np.unique(sid)) == N); ok["finite"] = bool(np.isfinite(Z).all() and np.isfinite(X).all() and np.isfinite(Y).all())
        binary = kind == "B"; ok["response"] = bool(np.isin(Y, (0, 1)).all()) == binary; al = np.concatenate([tr, va, te]); ok["splits"] = len(np.unique(al)) == N == len(al); ok["z_var"] = bool((Z.std(0) > 1e-8).all())
        same = bool(np.all(cnt == cnt[0])) and all(np.array_equal(X[st[i]:st[i] + cnt[i]], X[st[0]:st[0] + cnt[0]]) for i in range(N)); ok["bank"] = same == (bank is not None) and (not same or np.array_equal(bank, X[:cnt[0]]))
        if not all(ok.values()): raise ValueError(f"{toy}: input acceptance failed {ok}")
        g = np.random.default_rng([14, 600]).permutation(va); va_a, va_d = np.sort(g[:len(g) // 2]), np.sort(g[len(g) // 2:])
        def part(ids):
            r = np.concatenate([np.arange(st[i], st[i] + cnt[i]) for i in ids]); c = cnt[ids]; return dict(ids=ids, X=X[r], Y=Y[r], count=c, start=np.r_[0, np.cumsum(c)[:-1]], sid=np.repeat(np.arange(len(ids)), c))
        extra = dict(binary=np.array(binary), **({"bank": bank} if same else {}))
        if not dst.is_file(): save_npz(dst, Z=Z, train=tr, val_a=va_a, val_d=va_d, **part(np.sort(np.r_[tr, va])), **extra)
        ev = fz / "eval_only" / f"{toy}.npz"
        if not ev.is_file():
            with np.load(fe, allow_pickle=False) as a: E = {q: a[q] for q in a.files if q != "meta"}
            if not np.array_equal(np.sort(E["test"]), te) or len(E["T"]) != N: raise ValueError(toy + ": eval split mismatch")
            if not np.allclose(E["s9_2|z_std"], Z.std(0), rtol=1e-10): raise ValueError(toy + ": s9_2 scaler mismatch")
            save_npz(ev, Z_test=Z[te], Z_mean=Z.mean(0), Z_std=Z.std(0), **E)
        rows.append(dict(toy=toy, N=N, M=M, k=Z.shape[1], p=X.shape[1], binary=binary, bank=same, train=len(tr), val=len(va), test=len(te), trials_min=int(cnt.min()), trials_max=int(cnt.max()), source=str(fb), source_bytes=fb.stat().st_size,
                         source_sha256=sha(fb), eval_sha256=sha(fe), blind_sha256=sha(dst), evalfile_sha256=sha(ev), dataset_sha256=hashes["dataset"], latent_sha256=hashes["latent"], Z_hash=ahash(Z), utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
        print("prepared", toy, N, M, Z.shape[1], X.shape[1], "bank" if same else "random", flush=True)
    save_csv(fz / "source_manifest.csv", pd.DataFrame(rows)); return rows
