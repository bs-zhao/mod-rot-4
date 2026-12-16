"""F-only minimal frozen Decoder adapter. It is never imported by D."""
from pathlib import Path
import json

import numpy as np
from scipy.special import expit
import torch

from .common import LAB, sha

import sys
sys.path.insert(0, str(LAB.parents[1] / "nn" / "src"))
from modrot4_nn.net.discrete import DiscreteNPConfig, _make_decoder


class FrozenDecoder:
    def __init__(self, staged, frame):
        state = torch.load(staged, map_location="cpu", weights_only=True)
        cfg = DiscreteNPConfig(**state["config"])
        model = _make_decoder([cfg.x_dim + cfg.latent_dim, *cfg.decoder_hidden_dims, cfg.num_choices])
        model.load_state_dict(state["state"], strict=True)
        self.net = model.eval().double().requires_grad_(False)
        self.k = cfg.latent_dim
        self.continuous = cfg.num_choices == 1
        self.x_offset = np.array(state["x_mean"])
        self.x_scale = np.array(state["x_std"])
        self.offset = np.array(state["z_mean"]) if frame == "s9_2" else np.zeros(self.k)
        self.scale = np.array(state["z_std"]) if frame == "s9_2" else np.ones(self.k)
        self.ym, self.ys = state["y_mean"], state["y_std"]

    def _tree(self, values):
        nx = torch.as_tensor(self.x_offset)
        sx = torch.as_tensor(self.x_scale)
        oz = torch.as_tensor(self.offset)
        sz = torch.as_tensor(self.scale)
        u = torch.cat(((values[..., self.k:] - nx) / sx, oz + sz * values[..., :self.k]), dim=-1)
        output = self.net(u)
        return output[..., 0] * self.ys + self.ym if self.continuous else output[..., 1] - output[..., 0]

    def logits(self, v, x):
        inp = torch.as_tensor(np.column_stack((v, x)), dtype=torch.float64)
        with torch.no_grad():
            return self._tree(inp).numpy()

    def values(self, v, x):
        f = self.logits(v, x)
        return f if self.continuous else expit(f)

    def derivatives(self, v, x, only_gradient=False):
        inp = torch.as_tensor(np.column_stack((v, x)), dtype=torch.float64)
        def fn(a):
            y = self._tree(a)
            return y if self.continuous else y.sigmoid()
        gradient = torch.func.vmap(torch.func.grad(fn))
        grad = torch.cat([gradient(chunk) for chunk in inp.split(128)]).detach().numpy()
        if only_gradient:
            return grad
        hessian = torch.func.vmap(torch.func.hessian(fn))
        hess = torch.cat([hessian(chunk) for chunk in inp.split(128)]).detach().numpy()
        return grad, hess


def stage_checkpoint(source, expected, destination):
    """Run in the F/P preparer. Export only decoder tensors and scale metadata."""
    with np.load(source, allow_pickle=False) as f:
        meta = json.loads(str(f["meta"]))
        z, xm, xs = f["z"], f["x_mean"], f["x_std"]
    checkpoint = Path(meta["checkpoint_file"])
    if sha(checkpoint) != expected:
        raise ValueError("Frozen checkpoint changed")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    fields = dict(config=state["model_config"],
                  state={k.removeprefix("decoder."): v for k, v in state["model_state_dict"].items()
                         if k.startswith("decoder.")},
                  x_mean=xm.tolist(), x_std=xs.tolist(), z_mean=z.mean(0).tolist(), z_std=z.std(0).tolist(),
                  y_mean=meta["y_mean"], y_std=meta["y_std"])
    from .common import atomic
    atomic(destination, lambda f: torch.save(fields, f))
