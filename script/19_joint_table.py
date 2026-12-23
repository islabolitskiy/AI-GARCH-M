"""Generate Table E8 from complete 20-market bootstrap samples only."""
from importlib import import_module
from pathlib import Path
import numpy as np
import pandas as pd

tests = import_module('18_joint_reversal')
tab = import_module('09_tables')
END = r' \\'
MID = r'\midrule'


def result(var, key):
    d = tab.load(f'results/joint_{var}_{key}.pkl')
    B = tests.DRAWS[var]
    assert sorted(d['draws']) == list(range(B))
    assert d['markets'] == tab.MARKETS and d['key'] == key and d['var'] == var
    q = tests.LEVELS[key]
    grid = tests.QGRID if q is None else np.array([q])
    a = np.stack([d['obs']] + [d['draws'][i] for i in range(B)])
    assert a.shape == (B+1, 20, len(grid)) and np.isfinite(a).all() and (a >= 0).all()
    if q is not None:
        # Check all 120 ordinary-loss coefficients against the original unrestricted fits.
        e = pd.read_csv('results/stability.csv')
        e = e[(e['var']==var) & e.phi & (e.q==q)].set_index('index')
        ref, gain = np.asarray(d['checks']).T
        np.testing.assert_allclose(ref, e.loc[tab.MARKETS,'ai'], atol=1e-5)
        assert (gain >= 0).all()
        # The selected maximum can only raise the LR relative to the E3 start.
        original_stat = a[0].sum() - 2*gain.sum()
        print(var, key, 'LR gain vs E3 starts', 2*gain.sum(),
              'largest slope difference', np.max(abs(ref-d['slopes'])),
              'exceedances at E3 starts', (a[1:].sum((1,2)) >= original_stat).sum())
    pooled = a.sum(axis=1)
    stat = pooled.max(axis=1)
    exceed = int((stat[1:] >= stat[0]).sum())
    return dict(variance=var, test='sup' if q is None else 'fixed', reversal=True,
                q=grid[pooled[0].argmax()], statistic=stat[0], B=B,
                mean=np.mean(d['slopes']) if q is not None else np.nan, exceed=exceed, p=(1+exceed)/(1+B))


def table():
    rows = [r'\begin{table}[!htbp]\centering\small',
            r'\caption{Joint tests for ordinary negative shocks and extreme losses with reversal}',
            r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrr@{}}\toprule',
            r'\multicolumn{8}{l}{\textit{Panel A. Ordinary negative shocks with reversal, $H_0:\lambda_{2,i}=0$ for all $i$}}' + END,
            r' & & \multicolumn{3}{c}{$q=2.5\%$} & \multicolumn{3}{c}{$q=5\%$}' + END +
            r'\cmidrule(lr){3-5}\cmidrule(lr){6-8}',
            r'Variance & $B$ & Mean & $J$ & $p_B$ & Mean & $J$ & $p_B$' + END + MID]
    records = []
    for v,B in tests.DRAWS.items():
        cells = [tab.VNAME[v],str(B)]
        for key in ('025','05'):
            r = result(v,key)
            records.append(r)
            cells += ['%.3f'%r['mean'], '%.2f'%r['statistic'], '%.3f'%r['p']]
        rows.append(' & '.join(cells)+END)
    rows += [MID, r'\multicolumn{8}{l}{\textit{Panel B. Extreme losses, $H_0:\lambda_{\kappa,i}=0$ for all $i$}}' + END,
             r' & & \multicolumn{3}{c}{Without reversal (Table E5)} & \multicolumn{3}{c}{With reversal}' + END +
             r'\cmidrule(lr){3-5}\cmidrule(lr){6-8}',
             r'Variance & $B$ & sup-LR & $q^*$ & $p_B$ & sup-LR & $q^*$ & $p_B$' + END + MID]
    for v,B in tests.DRAWS.items():
        old = tab.panel_boot(v)
        assert old['B'] == B
        cells = [tab.VNAME[v],str(B)]
        base = dict(variance=v, test='sup', reversal=False, q=old['q_pool'], statistic=old['pool'],
                    B=B, exceed=round((1+B)*old['p_pool']-1), p=old['p_pool'])
        for r in (base, result(v,'sup')):
            records.append(r)
            cells += ['%.2f'%r['statistic'], ('$%g'% (100*r['q'])) + r'\%$', '%.3f'%r['p']]
        rows.append(' & '.join(cells)+END)
    rows += [r'\bottomrule\end{tabular*}',
             r'\par\smallskip\footnotesize\raggedright The tests pool all 20 indices. '
             r'In Panel A, $J$ sums LR statistics at a fixed $q$ with $\lambda_{\kappa,i}$ and $\phi_i$ unrestricted. '
             r'Mean is the cross-market average of $\hat\lambda_{2,i}$. '
             r'In Panel B, $q^*$ maximizes the sum of LR statistics with $\lambda_{2,i}$ unrestricted. '
             r'Both panels use $p_B=(1+\#\{T^*\ge T\})/(B+1)$ for the respective test statistic $T$.',
             r'\end{table}']
    df = pd.DataFrame(records)
    df.to_csv('results/joint_tests.csv',index=False)
    Path('../tables/tabE8.tex').write_text('\n'.join(rows)+'\n')
    print(df.to_string(index=False))


if __name__ == '__main__':
    table()
