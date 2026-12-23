"""Joint LR tests for ordinary negative shocks and extreme losses with linear reversal."""
from importlib import import_module
from pathlib import Path
import os
import pickle
import sys
import time

from joblib import Parallel, delayed
import numpy as np
import pandas as pd

from garchm import (Data, IX, NO_KAPPA, QGRID, filt, fit_frozen, kappa_q,
                    simulate, spec, starts_from, step1)

MARKETS = import_module('10_panel_bootstrap').MARKETS
BURN = 500
DRAWS = dict(garch=499, gjr=499, egarch=299)
LEVELS = {'025': .025, '05': .05, 'sup': None}


def models(var, q):
    # The restricted and unrestricted models both estimate phi.
    return (spec('mlag', var), spec('sign', var, ['phi']) if q is None else
            spec('mlag', var, ['lk', 'phi']), spec('ai', var, ['phi']))


def fit_model(sp, d, fixed, p, k, observed):
    starts = starts_from(sp, d, p) if observed else [p[sp.idx]]
    f = fit_frozen(sp, d, fixed, starts, k)
    if not np.isfinite(f['nll']) or f['nll'] >= 1e8:
        flat = p.copy()
        flat[1:7] = 0
        f = fit_frozen(sp, d, fixed, starts_from(sp, d, flat), k)
    if not np.isfinite(f['nll']) or f['nll'] >= 1e8:
        raise ValueError('Non-finite fit')
    return f


def estimate(d, specs, q, p1, p0, observed=False):
    first, restricted, full = specs
    if observed:
        z = filt(d, p1, vtype=first.vtype, want=('path',))['z']
    else:
        f = fit_model(first, d, None, p1, NO_KAPPA, False)
        z = filt(d, f['p'], vtype=first.vtype, want=('path',))['z']
    signs = (z < 0).astype(float)
    # Use the same estimated EVT threshold as E3 for each fixed-q test.
    # The sup-LR grid uses empirical quantiles as in Section 3.
    if q is None:
        ks = np.quantile(z[1:], QGRID)
        k0 = NO_KAPPA
    else:
        k0 = kappa_q(z[1:], [q])[q]
        ks = [k0]
    fixed = (signs, (z < k0).astype(float) if q is not None else np.zeros(d.T))
    null = fit_model(restricted, d, fixed, p0, k0, observed)
    lr = []
    for k in ks:
        fixed = (signs, (z < k).astype(float))
        alt = fit_model(full, d, fixed, null['p'], k, observed)
        stat = 2 * (null['nll'] - alt['nll'])
        if stat < -1e-5:
            raise ValueError('Invalid nested fit')
        lr.append(max(0., stat))
    return np.asarray(lr), null, alt


def compare_fixed(d, full, null_p, k, fixed, sign_p, lr, alt):
    # E3 initialized at the sign-asymmetric model. The nested LR fit starts
    # at the restricted model. Keep the better maximum, especially for EGARCH.
    ref = fit_model(full, d, fixed, sign_p, k, True)
    gain = ref['nll'] - alt['nll']
    if gain < 0:
        null_nll = filt(d, null_p, k, full.vtype, fixed)['nll']
        lr[0] = 2 * (null_nll - ref['nll'])
        alt.update(ref)
    return (ref['p'][IX['l2']], max(0., gain))


def original(var, key):
    q = LEVELS[key]
    specs = models(var, q)
    df = pd.read_csv('inputs/returns.csv', index_col='date')
    Z = pd.DataFrame(index=df.index, columns=MARKETS, dtype=float)
    params, obs, slopes, checks = [], [], [], []
    for m in MARKETS:
        r = df[m].dropna()
        d = Data(r.values)
        E = pickle.load(open(f'results/estimates_{m}.pkl','rb'))
        p1 = step1(d, var)['p']
        p0 = E['two'][var]['enc']['phi']['sign']['p']
        lr, null, alt = estimate(d, specs, q, p1, p0, True)
        if q is not None:
            checks.append(compare_fixed(d, specs[2], null['p'], null['kappa'], alt['frozen'], p0, lr, alt))
        z = filt(d, null['p'], null['kappa'], specs[1].vtype, null['frozen'], want=('path',))['z'][1:]
        Z.loc[r.index[1:],m] = (z-z.mean())/z.std()
        params.append((p1, null['p'], null['kappa'], d.T))
        obs.append(lr)
        if q is not None:
            slopes.append(alt['p'][IX['l2']])
    return dict(params=params, Z=Z.values, obs=np.stack(obs), slopes=slopes, checks=checks,
                markets=MARKETS, var=var, key=key, draws={})


def draw(b, var, key, params, Z):
    q = LEVELS[key]
    specs = models(var, q)
    rng = np.random.default_rng((20261115 if q is None else 20261212) + b)
    n = max(row[-1] for row in params) + BURN
    rows = Z[rng.integers(len(Z), size=n)]
    lr = []
    for i, (p1, p0, k, T) in enumerate(params):
        z = rows[:,i].copy()
        miss = np.isnan(z)
        z[miss] = rng.choice(Z[np.isfinite(Z[:,i]),i], miss.sum())
        r = simulate(z[:T+BURN], p0, k, specs[1].vtype)[0][BURN:]
        try:
            lr.append(estimate(Data(r), specs, q, p1, p0)[0])
        except Exception as exc:
            raise RuntimeError((var, key, b, MARKETS[i])) from exc
    return np.stack(lr)


def save(obj, path):
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        pickle.dump(obj, f)
    tmp.replace(path)


def run(var, key, jobs, target):
    path = Path(f'results/joint_{var}_{key}.pkl')
    if path.exists():
        with path.open('rb') as f:
            res = pickle.load(f)
    else:
        res = original(var, key)
        save(res, path)
    assert res['markets'] == MARKETS and res['key'] == key and res['var'] == var
    print(var, key, 'observed', res['obs'].sum(0).max(), flush=True)
    todo = [b for b in range(target) if b not in res['draws']]
    t0 = time.time()
    for j in range(0, len(todo), jobs):
        batch = todo[j:j+jobs]
        out = Parallel(n_jobs=jobs)(delayed(draw)(b, var, key, res['params'], res['Z']) for b in batch)
        assert np.isfinite(out).all()
        res['draws'].update(zip(batch, out))
        save(res, path)
        print(var, key, len(res['draws']), round(time.time()-t0,1), flush=True)


if __name__ == '__main__':
    jobs = int(os.environ.get('JOBS', '8'))
    if jobs == -1:
        jobs = os.cpu_count() or 1
    if jobs < 1:
        raise ValueError('Use JOBS=-1 or a positive number of workers')
    for key in sys.argv[1:] or LEVELS:
        for var, B in DRAWS.items():
            run(var, key, jobs, B)
