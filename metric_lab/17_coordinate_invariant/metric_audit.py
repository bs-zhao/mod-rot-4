"""Post-lock metric shape and Haar opportunity diagnostic."""
import sys
from common17 import FRAMES, LAB, LAB15, OUT, PANEL, csv_save, json_save, np, sha, summarize_archive, truth_inputs
from blind17 import split_draws, verify
from behavior17 import normalized_metric
from geometry17 import powers
from dsc.search import haar, plane

from pathlib import Path
from common17 import ROOT
sys.path.insert(0, str(ROOT / "metric_lab/16_orthogonal_recovery"))
from orthogonal import Moments, batch_readout, readout


def shape_dist(m, oracle):
    b = powers(oracle, -.5)
    e = np.linalg.eigvalsh(b @ m @ b)
    if e[0] <= 0:
        raise ValueError("Nonpositive shape eigenvalue")
    x = np.log(e)
    return float(np.linalg.norm(x - x.mean()) / np.sqrt(len(x)))


def metrics_for_model(raw, frame, v):
    g = raw[f"{frame}|train|historical|G"]
    cov = np.cov(v.T, ddof=0)
    formulas = dict(identity=np.eye(len(g)), inverse_covariance=np.linalg.inv(normalized_metric(cov)),
                    gradient_metric=normalized_metric(g))
    if np.linalg.cond(g) < 1e8:
        target = raw[f"{frame}|train|fisher_metric|G"]
        u = powers(g, -.5)
        p = powers(g, .5)
        estimated = u @ powers(p @ target @ p, .5) @ u
        mismatch = np.linalg.norm(estimated @ g @ estimated - target) / max(np.linalg.norm(target),1e-10)
        if mismatch < 1e-7:
            formulas["fisher_metric"] = np.linalg.inv(estimated @ estimated)
    return formulas


def main():
    b = OUT/"CI_B_E"
    a = OUT/"CI_A"
    verify(b)
    root = OUT/"CI_B_audit"
    root.mkdir(exist_ok=False)
    details, rate = [], []
    for model in PANEL:
        d, cap = truth_inputs(model)
        t = d["test"]["T"]
        k = t.shape[1]
        direct = LAB15/"frozen_inputs"/"direct"/f"{model}.npz"
        with np.load(direct, allow_pickle=False) as f:
            z = f["z"]
            train = split_draws([f["train"]], [192])[0]
            val = (z-f["center"])/f["scale"]
            coords = z[train], val[train]
        probes = (plane(np.eye(k),0,1,np.linspace(0,np.pi/2,16384,endpoint=False))
                  if k==2 else haar(k,4096,1701))
        for frame, v in zip(FRAMES, coords):
            V = d["test"]["z"] if frame=="s9" else d["test"]["scaled"]
            moment = Moments.from_data(t,V)
            baseline = readout(moment.correlation(d["test"][frame+"_star"]))[0]
            mcc, leak = batch_readout(moment.correlation(probes))
            allowed = (mcc>=baseline-.05)&(leak<cap)
            rate.append(dict(model=model,frame=frame,latent_dim=k,probes=len(probes),
                            passes=int(allowed.sum()),fraction_pass=float(allowed.mean())))
            with np.load(a/"losses"/f"{model}.npz",allow_pickle=False) as f, np.load(
                    b/"jobs"/model/"moments.npz",allow_pickle=False) as m:
                jac=f[frame+"|A"]
                oracle=jac.T@jac
                shapes=metrics_for_model(m,frame,v)
                for name in ("identity","inverse_covariance","gradient_metric","fisher_metric"):
                    available = name in shapes
                    details.append(dict(model=model,frame=frame,latent_dim=k,metric=name,available=available,
                                   shape_distance=(shape_dist(shapes[name],oracle) if available else None)))
    csv_save(root/"shape_distance.csv",details)
    csv_save(root/"random_gate.csv",rate)
    json_save(root/"manifest.json",dict(parent_lock_sha=sha(b/"candidate_lock.json"),oracle_source_sha=sha(a/"manifest.json"),
                                       known_A="signed metric shape diagnostic only"))
    summarize_archive(root.name,[x for x in root.iterdir() if x.is_file()],
                     [root/"shape_distance.csv",root/"random_gate.csv"])


if __name__=="__main__":
    main()
