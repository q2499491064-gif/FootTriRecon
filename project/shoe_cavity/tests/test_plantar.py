import numpy as np
import pytest

from shoe_cavity.plantar import Footbed, FootbedSpec, Footprint, PlantarPrior, Winkler, baseline_footbed, centre_of_pressure, design_footbed, evaluate, footbed_cost, lattice_density, tune_uniform_modulus


def make_footprint(h=8.0, sigma_free=3.0):
    x = np.arange(0.0, 264.0, h)
    y = np.arange(-56.0, 56.0 + 1e-9, h)
    X, Y = np.meshgrid(x, y, indexing="ij")
    # outline: a rounded elongated footprint; plantar height: heel and ball on the ground, a medial arch between them
    w = 48.0 * np.sin(np.pi * np.clip(X / 258.0, 0, 1)) ** 0.5
    mask = (np.abs(Y) < w) & (X > 3) & (X < 255)
    arch = 11.0 * np.exp(-(((X - 120.0) / 38.0) ** 2)) * np.clip((-Y + 20.0) / 50.0, 0, 1)
    p = np.where(mask, arch, 0.0)
    return Footprint(x, y, h, mask, np.zeros_like(p), p, PlantarPrior(sigma_free=sigma_free))


def test_settle_balances_load_and_centre_of_pressure():
    fp = make_footprint()
    wk = Winkler()
    X, Y = fp.xy()
    cop = centre_of_pressure(fp)
    P = fp.samples(5, seed=1)
    q, d = wk.settle(P - 0.0, np.full(P.shape[1], 0.3 / wk.T_mm), fp.h**2, X, Y, cop)
    F = (q / 1000.0 * fp.h**2).sum(axis=1)
    assert np.allclose(F, wk.load_n, rtol=1e-6)
    mx = (q / 1000.0 * fp.h**2 * (X - cop[0])).sum(axis=1)
    my = (q / 1000.0 * fp.h**2 * (Y - cop[1])).sum(axis=1)
    assert np.all(np.abs(mx) < 1e-4 * wk.load_n * 100) and np.all(np.abs(my) < 1e-4 * wk.load_n * 100)


def test_flat_foot_on_flat_bed_has_uniform_pressure():
    fp = make_footprint()
    wk = Winkler()
    X, Y = fp.xy()
    g = np.zeros((1, len(X)))
    cop = (X.mean(), Y.mean())
    q, d = wk.settle(g, np.full(len(X), 0.4 / wk.T_mm), fp.h**2, X, Y, cop)
    assert q.std() / q.mean() < 0.02
    assert q.mean() == pytest.approx(1000.0 * wk.load_n / (len(X) * fp.h**2), rel=1e-3)


def test_stiffer_bed_sinks_less():
    fp = make_footprint()
    wk = Winkler()
    X, Y = fp.xy()
    P = fp.samples(3, seed=2)
    cop = centre_of_pressure(fp)
    sinks = []
    for E in (0.25, 0.5, 1.0):
        q, d = wk.settle(P, np.full(P.shape[1], E / wk.T_mm), fp.h**2, X, Y, cop)
        sinks.append(d.mean())
    assert sinks[0] > sinks[1] > sinks[2]


def test_samples_follow_the_prior():
    fp = make_footprint()
    P = fp.samples(400, seed=3)
    mu, sg = fp.flat(fp.mu), fp.flat(fp.sigma)
    free = sg > 0.9 * fp.prior.sigma_free
    assert free.any()
    assert np.mean(P.std(axis=0)[free] / sg[free]) == pytest.approx(1.0, abs=0.3)  # clipped at the ground, so a little less
    assert np.all(P >= 0.0)
    anchored = sg < 1.0
    assert np.abs(P.mean(axis=0) - mu)[anchored].mean() < 0.3


def test_designed_footbed_beats_the_template_and_the_conformal_footbed():
    fp = make_footprint()
    wk = Winkler()
    spec = FootbedSpec(n_samples=16, maxfev=2500)
    fb = design_footbed(fp, wk, spec)
    assert np.all(fb.b >= 0) and np.all(fb.b <= spec.b_max + 1e-9)
    assert np.all(fb.E >= spec.E_lo - 1e-9) and np.all(fb.E <= spec.E_hi + 1e-9)
    cop = centre_of_pressure(fp)
    P = fp.samples(40, seed=77)  # fresh samples
    pk = lambda f: footbed_cost(fp, wk, spec, f.b, f.E, P, cop)  # noqa: E731  (the design objective on samples the design never saw)
    flat = tune_uniform_modulus(fp, wk, spec, baseline_footbed(fp, "flat", spec))
    conf = tune_uniform_modulus(fp, wk, spec, baseline_footbed(fp, "conformal", spec))
    assert pk(fb) < pk(flat)
    assert pk(fb) <= pk(conf)


def test_lattice_density_is_monotone_and_bounded():
    r = lattice_density(np.array([0.1, 0.3, 1.0, 100.0]))
    assert np.all(np.diff(r) > 0) and r.min() >= 0.02 and r.max() <= 0.6
