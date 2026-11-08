"""Plan A of the H6 report: a standing-foot prior over the FIND latents (shape z, pose p), added to the MVP fit as a Mahalanobis term.

The prior is a Gaussian with a shrunk PCA covariance of x = [z, p] (200 numbers) over frozen-FIND fits of standing scans (Ningbo 50 + UQ fBW;
the fits of `scripts/h6`); rank k and isotropic part s2 are chosen by cross-validated likelihood on those rows (`fit_cv`). Foot3D Multiview, people1/people2 and the sealed group never enter it. FL and FW are not touched: the prior acts on the
latents only, the scale of the fit stays with the registration and the B4 interval terms.

    C = U diag(lam) U^T + s2 (I - U U^T)          (lam = the k leading sample eigenvalues + s2)
    E(x) = 0.5 (x - mu)^T C^-1 (x - mu) / D        (D = 200; a typical held-out standing foot has E of about 0.5)
    dE/dx = C^-1 (x - mu) / D

How it enters a fit without editing the frozen fitting code: `attach(model, prior, ...)` registers a post-accumulate-grad hook on
`model.shapevec` and `model.posevec` (FOUND's FIND wrapper). After every `backward()` the hook adds `weight * dE/dx` to the gradient, which is
the gradient of `loss + weight * E`. The hook does not fire for `torch.autograd.grad` (used by the gradient-balance code of the refit scripts), so
those balances see the data terms only. A latent that gets no gradient at all in a backward gets no prior either (FIND's forward always
uses both, so in the fits both always have one). With `balance > 0` the weight of each latent is set at its first backward so that the prior gradient is
`balance` times the data gradient there (the idiom of `--heel-balance` / `--normal-balance`), then held for the rest of that model's life.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np
import torch

LATENT = 100                                      # FIND model_v1: shape and pose latents of 100 numbers each


@dataclass
class StandingPrior:
    mu: np.ndarray                                # (D,)
    U: np.ndarray                                 # (D, k) orthonormal
    lam: np.ndarray                               # (k,) leading eigenvalues
    s2: float                                     # isotropic variance of the rest
    meta: dict = field(default_factory=dict)

    @property
    def D(self):
        return len(self.mu)

    def precision_apply(self, d):
        """C^-1 d for d of shape (..., D), numpy or torch."""
        lib = torch if isinstance(d, torch.Tensor) else np
        U = self.U if lib is np else torch.as_tensor(self.U, dtype=d.dtype, device=d.device)
        w = (1.0 / self.lam - 1.0 / self.s2)
        w = w if lib is np else torch.as_tensor(w, dtype=d.dtype, device=d.device)
        return (d @ U) * w @ U.T + d / self.s2

    def energy(self, x):
        mu = self.mu if not isinstance(x, torch.Tensor) else torch.as_tensor(self.mu, dtype=x.dtype, device=x.device)
        d = x - mu
        return 0.5 * (d * self.precision_apply(d)).sum(-1) / self.D

    def grad(self, x):
        mu = self.mu if not isinstance(x, torch.Tensor) else torch.as_tensor(self.mu, dtype=x.dtype, device=x.device)
        return self.precision_apply(x - mu) / self.D

    def save(self, path):
        np.savez(path, mu=self.mu, U=self.U, lam=self.lam, s2=np.array(self.s2), meta=np.array(json.dumps(self.meta, ensure_ascii=False)))

    @staticmethod
    def load(path):
        z = np.load(path, allow_pickle=False)
        return StandingPrior(z['mu'].astype(np.float64), z['U'].astype(np.float64), z['lam'].astype(np.float64), float(z['s2']),
                             json.loads(str(z['meta'])))


K_GRID = (0, 2, 5, 10, 20, 30, 40, 60, 80, 100)
S2_GRID = (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 1.0, 1.25)    # times the mean per-dimension variance


def fit_ppca(X, k, s2):
    """Shrunk PCA: C = S_k + s2 I (S_k: the rank-k part of the sample covariance). The classic PPCA noise estimate (mean of the
    discarded eigenvalues) is far too small with n < D (they are mostly zero), and held-out feet then look 6x too unlikely."""
    X = np.asarray(X, float)
    n, D = X.shape
    mu = X.mean(0)
    _, s, Vt = np.linalg.svd(X - mu, full_matrices=False)
    ev = s ** 2 / (n - 1)
    k = min(k, len(ev))
    return StandingPrior(mu, Vt[:k].T.copy(), ev[:k] + s2, float(s2), dict(n=n, D=D, k=k, s2=float(s2)))


def log_likelihood(prior, Y):
    d = np.atleast_2d(Y) - prior.mu
    q = (d * prior.precision_apply(d)).sum(1)
    logdet = np.log(prior.lam).sum() + (prior.D - len(prior.lam)) * np.log(prior.s2)
    return -0.5 * (q + logdet + prior.D * np.log(2 * np.pi))


def fit_cv(X, folds=5, seed=0):
    """Rank k and noise s2 by `folds`-fold cross-validated Gaussian log-likelihood on the training rows; then refit on all of them."""
    X = np.asarray(X, float)
    n = len(X)
    fold = np.random.default_rng(seed).permutation(n) % folds
    vbar = float(X.var(0, ddof=1).mean())
    table = []
    for k in K_GRID:
        if k > n - n // folds - 2:
            continue
        for f in S2_GRID:
            ll = np.concatenate([log_likelihood(fit_ppca(X[fold != i], k, f * vbar), X[fold == i]) for i in range(folds)])
            table.append(dict(k=k, s2_factor=f, cv_loglik=float(ll.mean())))
    best = max(table, key=lambda r: r['cv_loglik'])
    prior = fit_ppca(X, best['k'], best['s2_factor'] * vbar)
    prior.meta.update(selection=dict(folds=folds, seed=seed, mean_dim_var=vbar, best=best, grid=table))
    return prior


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


class PriorHook:
    """The prior on one FIND model: hooks on shapevec and posevec, weight fixed or set by gradient balance at the first backward."""

    def __init__(self, model, prior: StandingPrior, weight=0.0, balance=0.0, log=None):
        if balance <= 0 and weight <= 0:
            raise ValueError('give weight > 0 or balance > 0')
        self.prior, self.balance, self.log = prior, float(balance), log
        self.params = (model.shapevec, model.posevec)
        self.weight = {0: float(weight), 1: float(weight)} if balance <= 0 else {}
        self.calls = 0
        self.first = {}
        self.handles = [p.register_post_accumulate_grad_hook(self._hook(i)) for i, p in enumerate(self.params)]

    def x(self):
        return torch.cat([p.detach().reshape(-1) for p in self.params])

    def _hook(self, i):
        def hook(p):
            x = self.x().double()
            g = self.prior.grad(x)[i * LATENT:(i + 1) * LATENT].to(p.grad.dtype).reshape(p.grad.shape)
            if i not in self.weight:
                g_data = float(p.grad.norm())
                self.weight[i] = self.balance * g_data / max(float(g.norm()), 1e-12)
                self.first[i] = dict(data_grad_norm=g_data, prior_grad_norm=float(g.norm()), weight=self.weight[i])
                if self.log:
                    self.log(f'shape prior: latent {("shape", "pose")[i]} weight {self.weight[i]:.4g} (balance {self.balance}, '
                             f'data grad {g_data:.3g}, prior grad {float(g.norm()):.3g})')
            p.grad.add_(self.weight[i] * g)
            self.calls += 1
        return hook

    def state(self):
        x = self.x().double()
        return dict(calls=self.calls, weight={('shape', 'pose')[i]: w for i, w in self.weight.items()}, balance=self.balance,
                    first_backward=self.first, energy=float(self.prior.energy(x)), energy_at_zero=float(self.prior.energy(torch.zeros_like(x))),
                    shape_norm=float(x[:LATENT].norm()), pose_norm=float(x[LATENT:].norm()))

    def remove(self):
        for h in self.handles:
            h.remove()


def attach(model, prior, weight=0.0, balance=0.0, log=print):
    return PriorHook(model, prior, weight=weight, balance=balance, log=log)
