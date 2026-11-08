import json
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'prior_a'))
from reconstruction.shape_prior.standing_prior import LATENT, StandingPrior, attach, fit_cv, fit_ppca, log_likelihood  # noqa: E402

D = 2 * LATENT


def sample(n=60, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(D, 8)) * 0.3
    return rng.normal(size=(n, 8)) @ A.T + rng.normal(size=(n, D)) * 0.3 + 0.2


def test_precision_is_inverse_covariance():
    p = fit_ppca(sample(), 5, 0.01)
    C = p.U @ np.diag(p.lam) @ p.U.T + p.s2 * (np.eye(D) - p.U @ p.U.T)
    d = np.random.default_rng(1).normal(size=D)
    assert np.allclose(p.precision_apply(d), np.linalg.solve(C, d), rtol=1e-6, atol=1e-8)
    assert np.isclose(log_likelihood(p, d[None])[0], -0.5 * (d - p.mu) @ np.linalg.solve(C, d - p.mu) - 0.5 * np.linalg.slogdet(2 * np.pi * C)[1])


def test_gradient_matches_energy():
    p = fit_ppca(sample(), 5, 0.01)
    x = torch.tensor(np.random.default_rng(2).normal(size=D), requires_grad=True)
    p.energy(x).backward()
    assert torch.allclose(x.grad, p.grad(x.detach()), atol=1e-10)


def test_cv_picks_low_rank_and_calibrates_heldout_energy():
    X = sample(120)
    p = fit_cv(X[:90])
    assert 2 <= p.meta['k'] <= 20
    assert 0.25 < np.median(p.energy(X[90:])) < 1.0          # about 0.5 for held-out rows from the same population


def test_save_load_roundtrip(tmp_path):
    p = fit_ppca(sample(), 5, 0.01)
    p.meta['note'] = '中文'
    p.save(tmp_path / 'p.npz')
    q = StandingPrior.load(tmp_path / 'p.npz')
    x = np.ones(D)
    assert np.isclose(p.energy(x), q.energy(x)) and q.meta['note'] == '中文'


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.shapevec = torch.nn.Parameter(torch.full((1, LATENT), 0.1))
        self.posevec = torch.nn.Parameter(torch.full((1, LATENT), -0.1))


def data_loss(m):
    return (m.shapevec ** 2).sum() + 3 * m.posevec.sum()


def test_hook_adds_weighted_prior_gradient_on_backward_only():
    p = fit_ppca(sample(), 5, 0.01)
    m = Model()
    h = attach(m, p, weight=2.0, log=None)
    g_auto = torch.autograd.grad(data_loss(m), [m.shapevec, m.posevec])
    assert torch.allclose(g_auto[0], 2 * m.shapevec.detach()) and h.calls == 0      # autograd.grad (gradient balances) sees the data only
    data_loss(m).backward()
    x = torch.cat([m.shapevec.detach().reshape(-1), m.posevec.detach().reshape(-1)]).double()
    gp = p.grad(x).float()
    assert torch.allclose(m.shapevec.grad[0], 2 * m.shapevec.detach()[0] + 2.0 * gp[:LATENT], atol=1e-6)
    assert torch.allclose(m.posevec.grad[0], torch.full((LATENT,), 3.0) + 2.0 * gp[LATENT:], atol=1e-6)
    assert h.calls == 2


def test_balance_sets_weight_at_first_backward_and_holds_it():
    p = fit_ppca(sample(), 5, 0.01)
    m = Model()
    h = attach(m, p, balance=0.3, log=None)
    data_loss(m).backward()
    x = torch.cat([m.shapevec.detach().reshape(-1), m.posevec.detach().reshape(-1)]).double()
    gp = p.grad(x)
    assert np.isclose(h.weight[0], 0.3 * float((2 * m.shapevec.detach()).norm()) / float(gp[:LATENT].norm()), rtol=1e-5)
    w = dict(h.weight)
    with torch.no_grad():
        m.shapevec.mul_(5)
    m.zero_grad()
    data_loss(m).backward()
    assert h.weight == w


def test_prior_moves_unobserved_latents_to_the_conditional_mean():
    X = sample()
    p = fit_ppca(X, 5, 0.05)
    m = Model()
    attach(m, p, weight=1.0, log=None)
    opt = torch.optim.Adam([m.shapevec, m.posevec], lr=0.01)
    for _ in range(3000):
        opt.zero_grad()
        ((m.shapevec[0, :10] - 0.5).square().sum() + 0 * m.posevec.sum()).backward()     # data see 10 of the 200 numbers
        opt.step()
    x = torch.cat([m.shapevec.detach().reshape(-1), m.posevec.detach().reshape(-1)]).double().numpy()
    C = p.U @ np.diag(p.lam) @ p.U.T + p.s2 * (np.eye(D) - p.U @ p.U.T)
    o, u = np.arange(10), np.arange(10, D)
    target = p.mu[u] + C[np.ix_(u, o)] @ np.linalg.solve(C[np.ix_(o, o)], x[o] - p.mu[o])      # dE/dx_u = 0 there
    start = np.r_[np.full(LATENT, 0.1), np.full(LATENT, -0.1)][u]
    assert np.abs(x[u] - target).mean() < 0.1 * np.abs(start - target).mean()


def test_sitecustomize_attaches_to_every_find(tmp_path):
    p = fit_ppca(sample(), 5, 0.01)
    p.save(tmp_path / 'prior.npz')
    pkg = tmp_path / 'lib' / 'FOUND'
    pkg.mkdir(parents=True)
    (pkg / '__init__.py').write_text('')
    (pkg / 'model.py').write_text(textwrap.dedent('''
        import torch
        class FIND(torch.nn.Module):
            def __init__(self, d):
                super().__init__()
                self.shapevec = torch.nn.Parameter(torch.zeros(1, 100))
                self.posevec = torch.nn.Parameter(torch.zeros(1, 100))
    '''))
    script = tmp_path / 'refit_demo.py'
    script.write_text(textwrap.dedent('''
        from FOUND.model import FIND
        m = FIND('x')
        (m.shapevec.sum() + m.posevec.sum()).backward()
        print('grad', float(m.shapevec.grad.abs().sum()))
    '''))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.join(ROOT, 'reconstruction', 'shape_prior', 'autoinstall'), str(tmp_path / 'lib')]),
               FTR_SHAPE_PRIOR=str(tmp_path / 'prior.npz'), FTR_SHAPE_PRIOR_BALANCE='0.3', FTR_SHAPE_PRIOR_LOG=str(tmp_path / 'log'),
               FTR_SHAPE_PRIOR_ONLY_IN='refit')
    out = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True, cwd=tmp_path)
    assert out.returncode == 0, out.stderr
    assert 'shape prior attached' in out.stdout
    rec = json.load(open(next((tmp_path / 'log').iterdir()), encoding='utf-8'))
    assert rec['models'][0]['calls'] == 2 and rec['models'][0]['balance'] == 0.3
    env['FTR_SHAPE_PRIOR_ONLY_IN'] = 'something_else'
    out = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True, cwd=tmp_path)
    assert out.returncode == 0 and 'shape prior attached' not in out.stdout


def shape_file(path, values, toe=None):
    rows = [dict(pair=k, ok=v is not None, s2m_mean=v, regions={'toe_all': {'absd': (toe or {}).get(k, 2.0)}}) for k, v in values.items()]
    json.dump(dict(rows=rows), open(path, 'w'))
    return str(path)


def test_judge_next_and_select(tmp_path, capsys):
    import judge
    cases = judge.FOOT3D_CASES
    base = shape_file(tmp_path / 'b.json', {c: 1.6 for c in cases})
    b01 = shape_file(tmp_path / 'b01.json', {c: 1.55 for c in cases})
    judge.main(['next', '--base', base, '--tried', f'b0.1={b01}'])
    assert capsys.readouterr().out.strip() == '0.3'
    b03 = shape_file(tmp_path / 'b03.json', {c: 1.54 for c in cases})
    gt = {'FL': 250.0, 'FW': 95.0}
    e1 = dict(rows={c: dict(GT=gt, **{f'B_{t}': dict(chamfer={'p2s': {'mean': m}}, sizes=gt) for t, m in
                                       (('recommended', 1.0), ('prior_a_b0.1', 1.1), ('prior_a_b0.3', 1.5))}) for c in cases})
    json.dump(e1, open(tmp_path / 'e1.json', 'w'))
    judge.main(['select', '--base', base, '--tried', f'b0.1={b01}', f'b0.3={b03}', '--e1', str(tmp_path / 'e1.json'), '--out', str(tmp_path / 's.json')])
    s = json.load(open(tmp_path / 's.json'))
    assert s['beta_star'] == 0.1           # 0.3 is within the tie margin and fails the Chamfer guard (+0.5 mm)


def test_judge_decide(tmp_path):
    import judge
    base = shape_file(tmp_path / 'b.json', {'a': 1.5, 'b': 1.7, 'c': 1.6})
    cand = shape_file(tmp_path / 'c.json', {'a': 1.4, 'b': 1.6, 'c': None})        # c failed: counts as infinitely bad
    sizes = [dict(pair=p, FL_true=250, FW_true=95, base=dict(FL=248, FW=95.5), cand=dict(FL=248, FW=95.5)) for p in 'abc']
    json.dump(sizes, open(tmp_path / 'sz.json', 'w'))
    json.dump(dict(guard_passed=True, beta_star=0.1), open(tmp_path / 's.json', 'w'))
    judge.main(['decide', '--base', base, '--cand', cand, '--sizes', str(tmp_path / 'sz.json'), '--selection', str(tmp_path / 's.json'), '--out', str(tmp_path / 'd.json')])
    d = json.load(open(tmp_path / 'd.json'))
    assert d['criteria']['S1']['passed'] is False or d['criteria']['S1']['cand'] < d['criteria']['S1']['base']
    assert d['criteria']['S3']['pass_base'] == 3 and d['criteria']['S3']['passed']


def test_judge_c5_only_after_s1_to_s4(tmp_path):
    import judge
    json.dump(dict(run_c5=False, criteria={}), open(tmp_path / 'no.json', 'w'))
    json.dump(dict(base=dict(FL=2.0, FW=1.0), cand=dict(FL=2.1, FW=1.05)), open(tmp_path / 'sd.json', 'w'))
    with pytest.raises(SystemExit):
        judge.main(['c5', '--decision', str(tmp_path / 'no.json'), '--sd', str(tmp_path / 'sd.json'), '--out', str(tmp_path / 'f.json')])
    json.dump(dict(run_c5=True, criteria={}), open(tmp_path / 'yes.json', 'w'))
    judge.main(['c5', '--decision', str(tmp_path / 'yes.json'), '--sd', str(tmp_path / 'sd.json'), '--out', str(tmp_path / 'f.json')])
    assert json.load(open(tmp_path / 'f.json'))['adopted'] is True
