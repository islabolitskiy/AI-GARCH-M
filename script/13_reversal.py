"""One-day forecasts. In each pair the smaller model already allows for reversal."""
import os
import pickle
from importlib import import_module

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import norm

from garchm import Data, IX, VAR, filt, fit, fit_frozen, kappa_q, returns, spec, starts_from
from garchm import NO_KAPPA

tables = import_module('09_tables')
MARKETS = tables.MARKETS
START, STEP = '2010-01-01', 250


def forecasts(index, var):
    path = f'results/reversal_{index}_{var}.pkl'
    if os.path.exists(path):
        return
    df = returns(index)
    r = df.r.values
    s0 = int(np.argmax(df.date.values >= np.datetime64(START)))
    F = np.full((len(r), 3), np.nan)
    p1 = None
    warm = [None] * 3
    for s in range(s0, len(r), STEP):
        e = min(s + STEP, len(r))
        d, dF = Data(r[:s]), Data(r[:e])
        dF.s2init = d.s2init
        p1 = fit(spec('mlag', var), d, warm=p1, n_rand=2, polish=False)['p']
        z = filt(dF, p1, vtype=VAR[var][1], want=('path',))['z']
        k = kappa_q(z[1:s], [0.05])[0.05]
        I = (z < 0).astype(float)
        for j, kind in enumerate(('mlag', 'sign', 'ai')):
            sp = spec(kind, var, ['phi'])
            if j == 0:
                f = fit(sp, d, warm=warm[j], n_rand=2, polish=False)
                fixed = None
            else:
                fixed = (I, (z < k).astype(float) if j == 2 else np.zeros(e))
                starts = starts_from(sp, d, warm[j - 1], n_rand=1)
                if warm[j] is not None:
                    starts.append(warm[j][sp.idx])
                f = fit_frozen(sp, d, (fixed[0][:s], fixed[1][:s]), starts, k if j == 2 else NO_KAPPA)
            warm[j] = f['p']
            a = filt(dF, f['p'], f['kappa'], sp.vtype, fixed, want=('path',))
            F[s:e, j] = r[s:e] - a['e'][s:e]
    assert np.isfinite(F[s0:]).all()
    with open(path + '.tmp', 'wb') as file:
        pickle.dump(dict(y=r[s0:], dates=df.date.values[s0:], F=F[s0:]), file)
    os.replace(path + '.tmp', path)
    print(index, var, flush=True)


def stats(var):
    out = []
    data = {m: tables.load(f'results/reversal_{m}_{var}.pkl') for m in MARKETS}
    for j in [1, 2]:
        for drop in [False, True]:
            dif = {}
            for m, a in data.items():
                dates = pd.DatetimeIndex(a['dates'])
                keep = dates.year != 2020 if drop else np.ones(len(dates), bool)
                y, f0, f1 = a['y'][keep], a['F'][keep, j-1], a['F'][keep, j]
                r2 = 1 - ((y - f1) ** 2).sum() / ((y - f0) ** 2).sum()
                p = tables.clark_west(y, f0, f1)
                f = (y - f0) ** 2 - (y - f1) ** 2 + (f0 - f1) ** 2
                dif[m] = pd.Series(f / y.var(), index=dates[keep])
                out.append((var, j, drop, m, len(y), 100 * r2, p))
            for name, markets in [('all', MARKETS), ('exUS', MARKETS[4:])]:
                x = pd.concat([dif[m] for m in markets], axis=1, sort=True).mean(axis=1).values
                p = norm.sf(x.mean() / np.sqrt(tables.nw_var(x) / len(x)))
                out.append((var, j, drop, name, len(x), np.nan, p))
    return out


if __name__ == '__main__':
    for v in ['gjr', 'garch', 'egarch']:
        Parallel(n_jobs=int(os.environ.get('JOBS', '4')))(delayed(forecasts)(m, v) for m in MARKETS)
        rows = stats(v)
        pd.DataFrame(rows, columns=['var','model','drop','index','N','r2','p']).to_csv(
            f'results/cw_{v}.csv', index=False)
