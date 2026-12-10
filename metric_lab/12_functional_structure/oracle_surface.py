"""Evaluation only: torch port of the current registered A-spec formulas.
Read all range/scale/centering values from get_spec (not stale A_SERIES prose).
Every port must agree with the source model's actual logit on sampled rows.
Never imported by blind search or inferred cache.
"""
import numpy as np
import torch

def oracle(model, pl, t_mean, t_std, check_T, check_X):
    from modrot4.model_specs import get_spec
    from s9curves.oracle import oracle_scalar
    spec=get_spec(model); k=spec.n_parameters
    xm=np.asarray(pl.x_mean); xs=np.asarray(pl.x_std)
    def as_tensor(a,w): return torch.as_tensor(a,dtype=w.dtype,device=w.device)
    def g(w):
        t=w[:k]*as_tensor(t_std,w)+as_tensor(t_mean,w)
        x=w[k:]*as_tensor(xs,w)+as_tensor(xm,w)
        if not model.startswith("A"):
            return oracle_scalar(model,torch.cat((t,x)),"logit")
        family=spec.base_id
        if spec.centered_input: x=2*x-1
        elif spec.centered_columns:
            x=torch.stack([2*v-1 if j in spec.centered_columns else v for j,v in enumerate(x.unbind())])
        x=x*spec.input_scale
        a,b=t[:2]
        if family=="A1": y=a*x[0]**b
        elif family=="A2": y=a*x[0]+b*x[1]+t[2]
        elif family=="A3": y=a*x[0]+a*b*x[1]
        elif family=="A5": y=a*x[0]+b*x[0]**2+t[2]*x[1]+t[3]
        elif family=="A6": y=a*x[0]+b*x[1]+t[2]*x[0]*x[1]+t[3]
        elif family=="A7": y=a*torch.exp(b*x[0])
        elif family=="A8": y=a*x[0]**b+spec.x2_weight*t[2]*t[3]*x[1]**b+t[2]*x[2]
        elif family=="A9":
            y=a+np.sqrt(3)*b*(x[0]-x[1])+1.5*np.sqrt(5)*t[2]*(x[0]**2-x[1]**2)+np.sqrt(3)*t[3]*(x[2]-x[3])
        elif family=="A10": y=a*x[0]**b+a*t[2]*x[1]**b+t[3]
        elif family=="A11":
            alpha,lam,gamma=[lo+(hi-lo)*t[i] for i,(lo,hi) in enumerate(spec.cpt_ranges)]
            lo,hi=spec.tau_range; tau=lo+(hi-lo)*t[3]
            def val(xx):
                gain,loss,p=xx.unbind()
                def weight(q):
                    q=torch.clamp(q,1e-12,1-1e-12)
                    return torch.sigmoid(gamma*(torch.log(q)-torch.log1p(-q)))
                return weight(p)*(2*gain)**alpha-lam*weight(1-p)*(2*loss)**alpha
            y=tau*(val(x[:3])-val(x[3:]))
        else: raise KeyError(family)
        if spec.logit_affine:
            scale,offset=spec.logit_affine; y=scale*(y-offset)
        return y
    # Compare source and port on actual rows including fixed-bank endpoints.
    for t in check_T[:4]:
        points=np.column_stack([np.tile((t-t_mean)/t_std,(len(check_X),1)),(check_X-xm)/xs])
        want=np.asarray(spec.logit(check_X,t)).reshape(-1)
        got=torch.vmap(g)(torch.as_tensor(points,dtype=torch.float64)).detach().numpy()
        if not np.allclose(got,want,atol=2e-8,rtol=2e-8):
            raise AssertionError((model,"oracle/source mismatch",float(np.max(np.abs(got-want)))))
    return g
