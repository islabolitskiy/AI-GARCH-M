"""Table E7. Compare four GJR specifications using joint draws from program 12."""
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from garchm import Data, IX, filt, fit_frozen, inference, spec, starts_from

down = import_module('12_downside')
tables = import_module('15_tables')
tab = tables.tab
KINDS = ('phi', 'first', 'asym', 'both')
MARKETS = down.MARKETS
END = r' \\'


def asym_diagnostic(d, kind, p0, signs, obs):
    """Conditional sandwich Wald test of equal reversal slopes, lambda_2 unrestricted."""
    model = spec('sign', 'gjr', down.EXTRA[kind])
    fit = fit_frozen(model, d, (signs, np.zeros(d.T)), starts_from(model, d, p0))
    np.testing.assert_allclose(fit['nll'], obs[3], atol=1e-6, rtol=0)
    inference(fit, d)
    c = np.array([int(f == 'phi') - int(f == 'phi_neg') for f in model.free])
    diff = c @ fit['p'][model.idx]
    se = np.sqrt(c @ fit['cov_bw'] @ c)
    assert np.isfinite(se) and se > 0
    return fit['p'][IX['phi']], fit['p'][IX['phi_neg']], 2 * norm.sf(abs(diff) / se)


def build():
    df = pd.read_csv('inputs/returns.csv', index_col='date')
    draws = [tables.draw_stats('gjr', k) for k in KINDS]
    values = np.column_stack([res['obs'][:, 1] for _, _, _, res in draws])
    p = np.column_stack([pb for _, _, pb, _ in draws])
    stats, records = [], []
    for kind, (t, G, pb, res) in zip(KINDS, draws):
        assert list(res['markets']) == MARKETS and G.shape == (999, 20)
        np.testing.assert_allclose(t**2, 2*(res['obs'][:, 2]-res['obs'][:, 3]), atol=1e-6)
        for start, signed in [(0, False), (0, True), (4, False)]:
            x = np.vstack([t, G])[:, start:]
            a = x.sum(1) / np.sqrt(x.shape[1]) if signed else (x*x).sum(1)
            stats.append([kind, start == 4, 'D' if signed else 'J', a[0], (1 + (a[1:] >= a[0]).sum()) / len(a)])
    for i, m in enumerate(MARKETS):
        d = Data(df[m].dropna().values)
        signs = []
        for j, (kind, (_, _, _, res)) in enumerate(zip(KINDS, draws)):
            p1, p0, _, T = res['pars'][i]
            assert T == d.T
            s = (filt(d, p1, want=('path',))['z'] < 0).astype(float)
            signs.append(s)
            if j >= 2:
                np.testing.assert_array_equal(s, signs[j-2])
                diagnostic = asym_diagnostic(d, kind, p0, s, res['obs'][i])
            else:
                diagnostic = (np.nan, np.nan, np.nan)
            records.append([m, kind, values[i,j], p[i,j], np.mean(s[:-1] != signs[0][:-1]), *diagnostic])
    diag = pd.DataFrame(records, columns=['index','model','lambda2','boot','changed','phi_plus','phi_minus','p_equal'])
    joint = pd.DataFrame(stats, columns=['model','ex_US','test','stat','boot'])
    diag.to_csv('results/reversal_checks.csv', index=False)
    joint.to_csv('results/reversal_joint.csv', index=False)
    print(joint.to_string(index=False))
    return values, p, diag, joint


def table():
    values, p, diag, joint = build()
    rows = [r'\begin{table}[!htbp]\centering\small',
            r'\caption{The downside coefficient under alternative treatments of short-run reversal}',
            r'\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{0.98}',
            r'\resizebox{0.93\linewidth}{!}{\begin{tabular}{lrrrr}\toprule',
            r'First step & None & Linear & None & Linear' + END,
            r'Second step & Linear & Linear & Asymmetric & Asymmetric' + END,
            r' & A & B & C & D' + END + r'\midrule',
            r'\multicolumn{5}{l}{\textit{Panel A. Individual estimates of $\lambda_2$ and bootstrap $p$-values}}' + END]

    def row(label, cells):
        rows.append(' & '.join([label, *cells]) + END)

    for m, bs, ps in zip(MARKETS, values, p):
        row(tab.MNAME[m], ['$%.3f%s$ $(%.3f)$' % (b, tab.stars(prob), prob) for b, prob in zip(bs, ps)])
    rows.append(r'\midrule')
    row('Mean', ['$%.3f$' % x for x in values.mean(0)])
    row('Positive', map(str, (values > 0).sum(0)))
    row(r'Positive, $p<0.05$', map(str, ((values > 0) & (p < .05)).sum(0)))
    row(r'Mean $|\Delta\hat\lambda_2|$ vs. A', ['---'] + ['$%.4f$' % x for x in abs(values[:,1:]-values[:,[0]]).mean(0)])
    rows += [r'\midrule', r'\multicolumn{5}{l}{\textit{Panel B. Joint tests of zero downside coefficients}}' + END]
    for j, name in enumerate([r'Pooled LR ($J$)',r'Signed root LR ($D$)',r'Pooled LR, excl. U.S.']):
        row(name, ['$%.2f$ $(%.3f)$' % (r.stat, r.boot) for r in joint.iloc[j::3].itertuples()])
    share = 100*diag[diag.model == 'first'].changed.mean()
    c, d = [int((diag[diag.model == k].p_equal < .05).sum()) for k in KINDS[2:]]
    def count(n):
        return 'one index' if n == 1 else f'{n} indices'

    rows += [r'\bottomrule\end{tabular}}',
             r'\par\smallskip\footnotesize\raggedright GJR variance, $\lambda_\kappa=0$. '
             r'Parentheses give bootstrap $p$-values from 999 joint draws. '
             r'$^{*}$, $^{**}$ and $^{***}$ denote significance at 10\%, 5\% and 1\%. '
             rf'Adding reversal in step 1 changes the sign indicator for {share:.2f}\% of observations on average across indices. '
             rf'The two-sided sandwich Wald test of $\phi_+=\phi_-$, conditional on the indicators, rejects at 5\% for {count(c)} in C and {count(d)} in D.',
             r'\end{table}']
    Path('../tables/tabE7.tex').write_text('\n'.join(rows) + '\n')


if __name__ == '__main__':
    table()
