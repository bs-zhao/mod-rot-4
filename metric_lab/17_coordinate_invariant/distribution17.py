"""Standardized marginal cumulants and finite-basis Copula dependence."""
import numpy as np
from scipy.stats import rankdata
from math import factorial

METHODS = ("cumulant3", "kurtosis", "cumulant36", "copula_poly", "copula_normal")


def scores(v):
    from scipy.special import ndtri
    v = v - v.mean(axis=0)
    n, k = v.shape
    pairs = np.triu_indices(k, 1)

    def loss(q, method):
        y = v @ q.swapaxes(-2, -1)
        if method.startswith("copula"):
            rank = (rankdata(y, axis=1, method="average") - .5) / n
            if method == "copula_normal":
                z = ndtri(rank)
                z = (z - z.mean(axis=1, keepdims=True)) / np.maximum(z.std(axis=1, keepdims=True), 1e-15)
                c = np.einsum("nsi,nsj->nij", z, z, optimize=True) / n
                return (c[:,pairs[0],pairs[1]]**2).mean(axis=1)
            z = 2*rank - 1
            phi = np.stack((np.sqrt(3) * z, np.sqrt(5)/2*(3*z*z - 1),
                            np.sqrt(7)/2*(5*z**3 - 3*z)), axis=-1)
            phi -= phi.mean(axis=1, keepdims=True)
            z = phi.reshape(len(q), n, 3*k)
            cross = (z.transpose(0,2,1) @ z / n).reshape(len(q), k,3,k,3)
            vals = cross.transpose(0,1,3,2,4)[:, pairs[0], pairs[1], :, :]
            return (vals * vals).reshape(len(q), -1).mean(axis=1)
        y /= np.maximum(np.sqrt(np.mean(y*y,axis=1,keepdims=True)), 1e-15)
        third = np.mean(y**3, axis=1)
        fourth = np.mean(y**4, axis=1) - 3
        if method == "cumulant3":
            return -np.mean(third**2, axis=1)
        if method == "kurtosis":
            return -np.mean(np.abs(fourth), axis=1)
        fifth = np.mean(y**5, axis=1) - 10 * third
        sixth = np.mean(y**6, axis=1) - 15 * fourth - 10 * third**2 - 15
        return -sum(np.mean(c*c, axis=1)/factorial(p)
                    for p,c in zip((3,4,5,6),(third,fourth,fifth,sixth)))
    return {m: lambda q,m=m: loss(q, m) for m in METHODS}
