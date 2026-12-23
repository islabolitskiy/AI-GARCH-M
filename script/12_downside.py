"""Residual bootstrap of lambda_2 = 0. The first step is repeated in each sample."""
import os
import pickle
import sys
import time
from importlib import import_module

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from garchm import (Data, IX, NO_KAPPA, VAR, filt, fit_frozen, kappa_q, simulate, spec,
                    starts_from)

MARKETS = import_module('10_panel_bootstrap').MARKETS
BURN = 500
SEED = 20261212
EXTRA = {'base': [], 'phi': ['phi'], 'full': ['l0', 'phi', 'psi'],
         'first': ['phi'], 'asym': ['phi', 'phi_neg'], 'both': ['phi', 'phi_neg']}


def second_type(var, kind):
    return spec('sign', var, EXTRA[kind]).vtype


def estimate(d, var, kind, p1, p0, observed=False):
    # Use the same sign indicator on both sides of the restriction, also in the GJR recursion.
    sp = spec('mlag', var, ['phi'] if kind in ('first', 'both') else [])
    starts = starts_from(sp, d, p1) if observed else [p1[sp.idx]]
    # A large simulated variance can make a filter started with nonzero l1 diverge.
    # A constant-mean start leaves the simulated sample and both fitted models unchanged.
    if kind == 'full':
        flat = p1.copy()
        flat[IX['l1']] = 0
        starts.append(flat[sp.idx])
    first = fit_frozen(sp, d, None, starts)
    if not np.isfinite(first['nll']):
        raise ValueError('First step did not converge')
    z = filt(d, first['p'], vtype=sp.vtype, want=('path',))['z']
    full = kind == 'full'
    k = kappa_q(z[1:], [0.05])[0.05] if full else NO_KAPPA
    fixed = ((z < 0).astype(float), (z < k).astype(float) if full else np.zeros(d.T))
    extra = EXTRA[kind]
    sp0 = spec('mlag', var, (['lk'] if full else []) + extra)
    sp1 = spec('ai' if full else 'sign', var, extra)
    if kind == 'base':
        f0 = first
    else:
        starts = starts_from(sp0, d, p0) if observed else [p0[sp0.idx], first['p'][sp0.idx]]
        if not observed and 'phi_neg' in extra:
            starts[-1] = starts[-1].copy()
            starts[-1][sp0.free.index('phi_neg')] = starts[-1][sp0.free.index('phi')]
        if full:
            starts.append(flat[sp0.idx])
        f0 = fit_frozen(sp0, d, fixed, starts, k)
    starts = starts_from(sp1, d, f0['p']) if observed else [f0['p'][sp1.idx]]
    f1 = fit_frozen(sp1, d, fixed, starts, k)
    lr = 2 * (f0['nll'] - f1['nll'])
    if not np.isfinite(lr) or lr < -1e-5:
        raise ValueError('Invalid nested likelihoods')
    return np.sign(f1['p'][IX['l2']]) * np.sqrt(max(lr, 0)), first['p'], f0, f1


def nulls(var, kind, markets):
    df = pd.read_csv('inputs/returns.csv', parse_dates=['date']).set_index('date')
    Z = pd.DataFrame(index=df.index, columns=markets, dtype=float)
    pars, obs = [], []
    for m in markets:
        E = pickle.load(open(f'results/estimates_{m}.pkl', 'rb'))
        r = df[m].dropna()
        d = Data(r.values)
        p1 = E['fam'][var]['mlag']['p']
        p0 = p1 if kind == 'base' else E['two'][var]['enc']['l0phipsi' if kind == 'full' else 'phi']['base']['p']
        if kind in ('first', 'both'):
            p1 = p0.copy()
        if 'phi_neg' in EXTRA[kind]:
            p0 = p0.copy()
            p0[IX['phi_neg']] = p0[IX['phi']]
        t, p1, f, a = estimate(d, var, kind, p1, p0, True)
        z = filt(d, f['p'], f['kappa'], second_type(var, kind), f['frozen'], want=('path',))['z'][1:]
        Z.loc[r.index[1:], m] = (z - z.mean()) / z.std()
        pars.append((p1, f['p'], f['kappa'], d.T))
        obs.append((t, a['p'][IX['l2']], f['nll'], a['nll']))
    return pars, Z.values, np.array(obs)


def draw(b, var, kind, pars, Z):
    rng = np.random.default_rng(SEED + b)
    n = max(x[-1] for x in pars) + BURN
    rows = Z[rng.integers(len(Z), size=n)]
    stats = []
    for i, (p1, p0, k, T) in enumerate(pars):
        z = rows[:, i].copy()
        miss = np.isnan(z)
        z[miss] = rng.choice(Z[np.isfinite(Z[:, i]), i], miss.sum())
        r = simulate(z[:T + BURN], p0, k, second_type(var, kind))[0][BURN:]
        t, _, _, _ = estimate(Data(r), var, kind, p1, p0)
        stats.append(t)
    return np.array(stats)


def run(var, kind, B, jobs):
    markets = MARKETS if var == 'gjr' and kind != 'full' else MARKETS[:3]
    path = f'results/down_{var}_{kind}.pkl'
    if os.path.exists(path):
        res = pickle.load(open(path, 'rb'))
    else:
        pars, Z, obs = nulls(var, kind, markets)
        res = dict(pars=pars, Z=Z, obs=obs, markets=markets, draws={})
    t0 = time.time()
    todo = [b for b in range(B) if b not in res['draws']]
    for j in range(0, len(todo), 40):
        batch = todo[j:j + 40]
        out = Parallel(n_jobs=jobs)(delayed(draw)(b, var, kind, res['pars'], res['Z']) for b in batch)
        res['draws'].update(zip(batch, out))
        with open(path + '.tmp', 'wb') as f:
            pickle.dump(res, f)
        os.replace(path + '.tmp', path)
        print(var, kind, len(res['draws']), round(time.time() - t0, 1), flush=True)


if __name__ == '__main__':
    for pair in sys.argv[2:] or ['gjr_phi', 'gjr_base', 'garch_phi', 'garch_base', 'egarch_phi', 'egarch_base', 'gjr_full']:
        run(*pair.split('_'), int(sys.argv[1]), int(os.environ.get('JOBS', '4')))
