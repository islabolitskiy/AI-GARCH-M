"""The ordinary negative coefficient at fixed q, persistence and local overnight rates."""
import os
from importlib import import_module

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from garchm import Data, IX, VAR, fit, fit_frozen, inference, returns, se, spec, starts_from, step1, wald, kappa_q

tables = import_module('09_tables')
MARKETS = tables.MARKETS
AREA = dict(zip(MARKETS, 'US US US US CA BR MX GB EZ EZ EZ CH EZ JP - AU KR IN - -'.split()))
QS = [0.01, 0.025, 0.05, 0.10]


def beta(f):
    return f['p'][IX['l2']], se(f, 'l2'), wald(f, ['l2'])[1]


def mean_models(d, var, z, kap, sg=None, phi=False):
    I = (z < 0).astype(float)
    extra = ['phi'] if phi else []
    if sg is None:
        base = fit(spec('mlag', var, extra), d, n_rand=3)
        sp = spec('sign', var, extra)
        sg = inference(fit_frozen(sp, d, (I, np.zeros(d.T)), starts_from(sp, d, base['p'])), d)
    sp = spec('ai', var, extra)
    out = []
    for q, k in kap.items():
        fixed = (I, (z < k).astype(float))
        a = inference(fit_frozen(sp, d, fixed, starts_from(sp, d, sg['p']), k), d)
        out.append((q, *beta(sg), *beta(a), a['p'][IX['lk']], wald(a, ['lk'])[1]))
    return out


def stability(m):
    E = tables.load(f'results/estimates_{m}.pkl')
    d = Data(returns(m).r.values)
    rows = []
    for var in VAR:
        sub = E['two'][var]
        I = E['fam'][var]['sign']['frozen'][0]
        # Obtain the residuals that generated the stored indicators, including the tails.
        z = step1(d, var)['z']
        assert np.array_equal(z < 0, I)
        assert np.allclose(list(kappa_q(z[1:], QS).values()), list(sub['kap'].values()), atol=1e-5)
        for phi in [False, True]:
            sg = sub['enc']['phi']['sign'] if phi else E['fam'][var]['sign']
            vals = mean_models(d, var, z, sub['kap'], sg, phi)
            rows.extend((m, var, phi, *x) for x in vals)
    return rows


def excess(m):
    df = returns(m, end='2025-12-31')
    rates = pd.read_csv('inputs/overnight.csv', index_col=0)
    # Annual per cent in the preceding month, accrued over the close-to-close interval.
    mon = (df.date.dt.to_period('M') - 1).astype(str)
    rate = rates.loc[mon, 'IRSTCI01' + AREA[m] + 'M156N'].values
    days = df.date.diff().dt.days.fillna(1).values
    rf = 100 * np.log1p(rate / 100 * days / 365)
    assert np.isfinite(rf).all() and (days > 0).all()
    rows = []
    for net in [False, True]:
        d = Data(df.r.values - net * rf)
        z = step1(d, 'gjr')['z']
        kap = kappa_q(z[1:], [0.025])
        for phi in [False, True]:
            val = mean_models(d, 'gjr', z, kap, phi=phi)[0]
            rows.append((m, d.T, rf.mean(), rf.std(), net, phi, *val))
    return rows


def persistence():
    E = tables.load('results/estimates_SPX.pkl')
    rows = []
    for k in ['sign', 'ai05']:
        f = E['fam']['gjr'][k]
        p, z = f['p'], f['path']['z'][1:]
        a, g, b = (p[IX[j]] for j in ('a', 'g', 'b'))
        c = (z[z < 0] ** 2).sum() / (z ** 2).sum()
        rows.append([k, c, a + g / 2 + b, a + g * c + b, a + g * np.mean(z ** 2 * f['frozen'][0][1:]) / np.mean(z ** 2) + b])
    pd.DataFrame(rows, columns=['model', 'c', 'symmetric', 'empirical', 'fixed']).to_csv('results/persistence.csv', index=False)


if __name__ == '__main__':
    persistence()
    cols = ['q', 'sign', 'se', 'p', 'ai', 'se_ai', 'p_ai', 'tail', 'p_tail']
    for name, func, ids, keys in [('excess', excess, [m for m in MARKETS if AREA[m] != '-'], ['index','T','rf','sd','net','phi']),
                                   ('stability', stability, MARKETS, ['index','var','phi'])]:
        rows = Parallel(n_jobs=int(os.environ.get('JOBS', '2')))(delayed(func)(m) for m in ids)
        a = pd.DataFrame([v for group in rows for v in group], columns=keys + cols)
        a['change'] = a.ai - a.sign
        assert a.notna().all().all()
        a.to_csv(f'results/{name}.csv', index=False)
        print(name, len(a), flush=True)
