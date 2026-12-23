"""Oracle control for nonlinear metric, connection and local polar gauge."""
from affine import challenger, probes, setup, bridges, torch
from common17 import FRAMES, LAB16, OUT, PANEL, csv_save, historical_metrics, json_save, load_json, np, sha, summarize_archive, truth_inputs
from geometry17 import affine_conditions, jets, polar, powers, pull
from score17 import dual_rotation, historical, moment


def connection_remove(fields, j, h):
    grad, H, cross = fields
    k = j.shape[-1]
    con = np.linalg.solve(j, h.reshape(len(j),k,k*k)).reshape(h.shape)
    return grad, H - np.einsum("nxi,niab->nxab", grad, con), cross


def model(model_id, root, schemes):
    dataset, _ = truth_inputs(model_id)
    tr, va = dataset["train"], dataset["validation"]
    truth = tr["T"]
    t = (np.concatenate((truth, va["T"]))-truth.mean(0))/truth.std(0)
    old = LAB16/"ORTHO01"
    all_fields, _, _, meta = setup(old, model_id, load_json(old/"source_manifest.json"))
    match_idx = np.array([(tr["subjects"] == p).nonzero()[0][0] for p in meta["subjects"]])
    oracle = all_fields["T"]
    k = t.shape[1]
    qr = probes(k)
    rr = dual_rotation(qr)
    baseline = historical(moment(oracle), qr, schemes, rr)
    base_tol = historical(moment(oracle), qr, schemes, rr, zero_roundoff=True)
    result = []
    for frame in FRAMES:
        key = "z" if frame=="s9" else "scaled"
        v = np.concatenate((tr[key],va[key]))
        fits, _ = bridges(v,t,np.arange(len(truth)),np.arange(len(truth),len(t)))
        q, b, _ = affine_conditions(fits[1][1][0],[0.,1.])
        j,h = jets(q,b,fits[3][1][match_idx],fits[3][2][match_idx])["cubic_full"]
        ratio = np.linalg.cond(j)
        if (ratio > 1e8).any():
            result.append(dict(model=model_id,frame=frame,status="locally_singular",
                               worst_j=float(ratio.max())))
            continue
        ordinary = pull(oracle,j,h)
        con = connection_remove(ordinary,j,h)
        expected = pull(oracle,j)
        err = max(np.linalg.norm(a-b)/max(np.linalg.norm(raw),np.linalg.norm(b),1e-12)
                  for raw,a,b in zip(ordinary,con,expected))
        if err > 2e-8:
            raise ValueError("Connection did not remove the inhomogeneous Hessian term")
        # Reuse the equivalent direct contraction after checking cancellation.
        # This prevents roundoff in zero UU blocks from acquiring unit relative weight.
        con = expected
        local_u = np.stack([powers(a.T@a,-.5) for a in j])
        rotation = j @ local_u
        polar_jitter = float(np.median(np.linalg.norm(rotation-np.eye(k),axis=(-1,-2))))
        cleaned = pull(con,local_u)
        transported = pull(cleaned,rotation.transpose(0,2,1))
        ref = historical(moment(transported), qr, schemes, rr, zero_roundoff=True)
        if not np.allclose(ref,base_tol,atol=2e-8,rtol=1e-8):
            raise ValueError("Known local transport changed the oracle scores")
        for name, data in (("ordinary",ordinary),("connection_only",con),("metric_only",pull(ordinary,local_u)),
                            ("metric_and_connection",cleaned),("known_transport",transported)):
            # Use the same roundoff treatment in every arm of this supplementary experiment.
            obj = historical(moment(data),qr,schemes,rr,zero_roundoff=True)
            hh, anyq, median = challenger(obj)
            for i, rule in enumerate(schemes):
                result.append(dict(model=model_id,frame=frame,arm=name,metric=rule,status="ok",
                   haar_challenger=bool(hh[i]),any_challenger=bool(anyq[i]),
                   median_haar_delta=float(median[i]),worst_j=float(ratio.max()),polar_jitter=polar_jitter,
                   relative_connection_identity_error=float(err)))
    json_save(root/"jobs"/f"{model_id}.json",result)
    print(root.name,model_id,len(result),flush=True)
    return result, meta


def main():
    torch.set_num_threads(1)
    root = OUT/"CI_E_oracle"
    root.mkdir(exist_ok=False,parents=True)
    rules = historical_metrics()
    rows, provenance = [], {}
    for name in PANEL:
        r, m = model(name,root,rules)
        provenance[name] = m
        rows.extend(r)
    csv_save(root/"comparison.csv",rows)
    final = []
    for frame in FRAMES:
        for arm in ("ordinary","connection_only","metric_only","metric_and_connection","known_transport"):
            for rule in rules:
                d=[r for r in rows if (r.get("frame"),r.get("arm"),r.get("metric")) == (frame,arm,rule)]
                final.append(dict(frame=frame,metric=rule,arm=arm,valid=len(d),denominator=30,
                         haar_challenger=sum(r["haar_challenger"] for r in d),
                         any_challenger=sum(r["any_challenger"] for r in d)))
    csv_save(root/"coverage.csv",final)
    json_save(root/"manifest.json",dict(models=provenance,rules=rules,
              roundoff="64 epsilon per block, common across arms",identity="transport returns known T derivatives"))
    summarize_archive(root.name,[p for p in root.rglob("*") if p.is_file()],[root/"coverage.csv"])


if __name__=="__main__":
    main()
