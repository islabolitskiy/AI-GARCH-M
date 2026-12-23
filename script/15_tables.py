"""Supplement E. Use the unrounded estimates for all classifications."""
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

from garchm import IX, returns, se, wald

tab = import_module('09_tables')
MARKETS, MNAME, VARS, VNAME = tab.MARKETS, tab.MNAME, tab.VARS, tab.VNAME
AREA = import_module('14_checks').AREA
END = r' \\'
MID = r'\midrule'
B = 999


def write(n, title, spec, header, rows, note):
    lines = [r'\begin{table}[htbp]\centering\small', r'\caption{' + title + '}',
             r'\resizebox{\textwidth}{!}{\begin{tabular}{' + spec + r'}\toprule',
             *header, *rows, r'\bottomrule\end{tabular}}', r'\par\smallskip\footnotesize\raggedright ' + note,
             r'\end{table}']
    if n == 2:
        lines[0] = r'\begin{table}[!htbp]\centering\small\renewcommand{\arraystretch}{0.93}'
        lines[2] = lines[2].replace(r'\textwidth', r'0.88\textwidth')
    Path(f'../tables/tabE{n}.tex').write_text('\n'.join(lines) + '\n')


def pval(p, decimals=3):
    return '$<0.001$' if p < .001 else f'${p:.{decimals}f}$'


def tab_e1():
    meta = pd.read_csv('inputs/indices.tsv', sep='\t').set_index('ticker')
    rows = []
    for i, m in enumerate(MARKETS):
        key = '^' + ('GSPC' if m == 'SPX' else m)
        r, a = returns(m), meta.loc[key]
        ticker = r'\texttt{\textasciicircum ' + key[1:] + '}'
        if i in (7, 13):
            rows.append(MID)
        rows.append(f"{MNAME[m]} & {ticker} & {a.currency} & {a.type} & {r.date.min():%d %b %Y} & "
                    f"{r.date.max():%d %b %Y} & {len(r)} & {AREA[m].replace('-', '---')}" + END)
    head = [r'Index & Ticker & Currency & Return & First & Last & $T$ & Rate' + END + MID]
    note = (r'Yahoo Finance tickers. First and last refer to daily log returns. $T$ is the number of returns. '
            r'Total denotes an index that reinvests dividends. The last column gives the area code in the OECD '
            r'overnight rate series used in Table E6. EZ denotes the euro area.')
    write(1, 'Stock indices and trading dates', 'lllcllrl', head, rows, note)


def draw_stats(v, kind):
    d = tab.load(f'results/down_{v}_{kind}.pkl')
    assert sorted(d['draws']) == list(range(B))
    G = np.stack([d['draws'][i] for i in range(B)])
    t = d['obs'][:, 0]
    assert np.isfinite(G).all() and np.isfinite(t).all()
    pb = (1 + (abs(G) >= abs(t)).sum(0)) / (B + 1)
    return t, G, pb, d


def tab_e2():
    P = {(v, k): draw_stats(v, k) for v in VARS for k in ('base', 'phi')}
    full = draw_stats('gjr', 'full')
    rows, check = [], []

    def values(v, k, i, m, a, res):
        if k == 'base':
            f = a['fam'][v]['sign']
        elif k == 'phi':
            f = a['two'][v]['enc']['phi']['sign']
        else:
            f = a['two'][v]['enc']['l0phipsi']['ai']
        b, s, p = f['p'][IX['l2']], se(f, 'l2'), wald(f, ['l2'])[1]
        t, _, pb, d = res
        assert m == d['markets'][i]
        assert abs(b - d['obs'][i, 1]) < 1e-4, (v, k, m, b, d['obs'][i,1])
        check.append([m, v, k, b, s, p, t[i]**2, pb[i]])
        return [f'${b:.3f}$', f'$({s:.3f})$', pval(p), pval(pb[i])]

    for v in ('gjr','garch','egarch'):
        rows.append(r'\multicolumn{9}{l}{\textit{' + VNAME[v] + '}}' + END)
        for i, m in enumerate(MARKETS if v == 'gjr' else MARKETS[:3]):
            a = tab.load(f'results/estimates_{m}.pkl')
            cells = [MNAME[m]]
            for k in ('base','phi'):
                cells.extend(values(v, k, i, m, a, P[v,k]))
            rows.append(' & '.join(cells) + END)
        rows.append(MID)
    rows.append(r'\multicolumn{9}{l}{\textit{GJR, equation (3) with $\lambda_\kappa$ unrestricted, $q=5\%$}}' + END)
    for i, m in enumerate(MARKETS[:3]):
        a = tab.load(f'results/estimates_{m}.pkl')
        rows.append(' & '.join([MNAME[m]] + ['']*4 + values('gjr', 'full', i, m, a, full)) + END)
    head = [r' & \multicolumn{4}{c}{Sign-asymmetric} & \multicolumn{4}{c}{With reversal}' + END +
            r'\cmidrule(lr){2-5}\cmidrule(lr){6-9}',
            r'Index' + 2 * r' & $\hat\lambda_2$ & SE & $p_W$ & $p_B$' + END + MID]
    note = (r'SE and $p_W$ are the sandwich standard error and the two-sided Wald $p$-value, conditional on the indicators. '
            r'$p_B$ is the bootstrap $p$-value of the LR test of $\lambda_2=0$ ($B=999$). '
            r'The last three rows also include $\lambda_0\sigma_t^2$, $\psi\varepsilon_{t-1}^2$ and the extreme loss term on both sides of the test.')
    write(2, r'Inference for $\lambda_2$', 'lrrrrrrrr', head, rows, note)
    pd.DataFrame(check, columns=['index','var','model','b','se','wald','LR','boot']).to_csv('results/downside.csv',index=False)


def tab_e3():
    a = pd.read_csv('results/stability.csv')
    rows = []
    for v in VARS:
        for q in (.01, .025, .05, .10):
            row = [VNAME[v] if q == .01 else '', f'${100*q:g}\\%$']
            for phi in (False,True):
                d = a[(a['var'] == v) & (a.phi == phi) & (a.q == q)]
                assert len(d) == 20
                x = abs(d.change)
                row.extend([f'${x.mean():.4f}$', f'${x.max():.4f}$', str(sum(d.ai>0)),
                            str(sum((d.ai>0) & (d.p_ai<.05))), str(sum((d.ai<0) & (d.p_ai<.05)))])
            rows.append(' & '.join(row) + END)
        rows.append(MID)
    rows.pop()
    head = [r' & & \multicolumn{5}{c}{Without reversal} & \multicolumn{5}{c}{With reversal}' + END +
            r'\cmidrule(lr){3-7}\cmidrule(lr){8-12}',
            r'Variance & $q$' + 2 * r' & Mean & Max & $N_+$ & $S_+$ & $S_-$' + END + MID]
    note = (r'Mean and Max refer to $|\hat\lambda_2^{AI}(q)-\hat\lambda_2^{Sign}|$ over the 20 indices. '
            r'$N_+$ counts positive $\hat\lambda_2^{AI}(q)$, and $S_+$ and $S_-$ count significant positive and negative estimates. '
            r'The two-sided sandwich Wald test of $\lambda_2=0$ leaves $\lambda_\kappa$ unrestricted. '
            r'Tests are pointwise at 5\%, conditional on the first-step indicators.')
    write(3, r'The downside coefficient when the extreme loss term is included', 'll'+'r'*10, head, rows, note)


def tab_e4():
    D = {v: pd.read_csv(f'results/cw_{v}.csv').set_index(['model','drop','index']) for v in VARS}
    head = [r' & \multicolumn{4}{c}{Add the downside term} & \multicolumn{4}{c}{Add the extreme loss term}' +
            END + r'\cmidrule(lr){2-5}\cmidrule(lr){6-9}',
            r' & Full & & Excl.\ 2020 & & Full & & Excl.\ 2020 & ' + END,
            r'Index' + 4 * r' & $R^2_{OS}$ & $p_{CW}$' + END + MID]
    rows = [r'\multicolumn{9}{l}{\textit{Panel A. GJR}}' + END]
    for m in MARKETS:
        cells = [MNAME[m]]
        for j in (1,2):
            for drop in (False,True):
                x = D['gjr'].loc[(j,drop,m)]
                cells.extend([f'${x.r2:.3f}$', pval(x.p)])
        rows.append(' & '.join(cells) + END)
    rows.extend([MID, r'\multicolumn{9}{l}{\textit{Panel B. Pooled Clark--West $p$-values}}' + END])
    for v in VARS:
        for name, label in [('all','all'),('exUS','excl. U.S.')]:
            cells = [VNAME[v] + ', ' + label]
            for j in (1,2):
                for drop in (False,True):
                    cells.extend(['', pval(D[v].loc[(j,drop,name),'p'],4)])
            rows.append(' & '.join(cells) + END)
    note = (r'One-day forecasts from January 2010. All three models include $\phi\varepsilon_{t-1}$. '
            r'The first comparison adds $\lambda_2 I_{t-1}\sigma_{t-1}^2$ to GARCH-M, the second adds '
            r'$\lambda_\kappa\tilde I_{t-1}\sigma_{t-1}^2$ at $q=5\%$ to the sign-asymmetric model. '
            r'$R^2_{OS}$ is in per cent relative to the smaller model in each pair. '
            r'Excl.\ 2020 drops forecast errors in 2020. The forecasts for later years still use those observations. '
            r'Panel B uses the same pooling and one-sided test as Table 4.')
    write(4, 'Do the indicators improve forecasts once reversal is allowed for?', 'lrrrrrrrr', head, rows, note)


def tab_e5():
    head = [r' & & \multicolumn{3}{c}{LR} & \multicolumn{3}{c}{Signed root LR}' +
            END + r'\cmidrule(lr){3-5}\cmidrule(lr){6-8}',
            r'Variance & $B$ & Statistic & $q$ & $p_B$ & Statistic & $q$ & $p_B$' + END + MID]
    rows = [r'\multicolumn{8}{l}{\textit{Panel A. Downside term, GJR}}' + END]
    for k, label in [('base','Without reversal'),('phi','With reversal')]:
        t, G, _, d = draw_stats('gjr', k)
        for start in ([0,4] if k == 'phi' else [0]):
            x, y = t[start:], G[:, start:]
            s, sb = np.sum(x**2), np.sum(y**2, axis=1)
            z, zb = x.sum()/np.sqrt(len(x)), y.sum(1)/np.sqrt(len(x))
            cells = [label if start == 0 else r'\quad excl. U.S.', str(B), f'${s:.2f}$', '---',
                     pval((1 + sum(sb >= s))/(B + 1)), f'${z:.2f}$', '---', pval((1 + sum(zb >= z))/(B + 1))]
            rows.append(' & '.join(cells) + END)
    rows.extend([MID, r'\multicolumn{8}{l}{\textit{Panel B. Extreme loss term, supremum over $q$}}' + END])
    for v in VARS:
        a = tab.panel_boot(v)
        assert a['B'] == {'garch':499, 'gjr':499, 'egarch':299}[v]
        cells = [VNAME[v], str(a['B']), f"${a['pool']:.2f}$", f"${100*a['q_pool']:g}\\%$",
                 pval(a['p_pool']), f"${a['sgn']:.2f}$", f"${100*a['q_sgn']:g}\\%$", pval(a['p_sgn'])]
        rows.append(' & '.join(cells) + END)
    note = (r'Panel A tests that all downside coefficients are zero, with $\lambda_\kappa=0$. '
            r'Panel B tests that all extreme loss coefficients are zero, with $\lambda_2$ unrestricted and $\phi=0$, '
            r'as in Table 3. The two statistics can attain their maxima at different $q$. '
            r'The bootstrap draws dates jointly. The signed test is one-sided.')
    write(5, 'Joint tests across markets', 'lrrrrrrr', head, rows, note)


def tab_e6():
    x = pd.read_csv('results/excess.csv').set_index(['index','net','phi'])
    head = [r' & & & \multicolumn{2}{c}{$\hat\lambda_2$} & \multicolumn{2}{c}{$\hat\lambda_2\mid\phi$} & '
            r'\multicolumn{2}{c}{$\hat\lambda_2^{AI}\mid\phi$} & \multicolumn{2}{c}{$\hat\lambda_\kappa\mid\phi$}' +
            END + r'\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}',
            r'Index & $T$ & $\bar r_f$' + 4 * ' & Raw & Excess' + END + MID]
    rows = []
    for m in MARKETS:
        if AREA[m] == '-':
            continue
        a = x.loc[(m,False,False)]
        cells = [MNAME[m],str(int(a['T'])), f'${a.rf:.4f}$']
        for phi, col, pv in [(False,'sign','p'), (True,'sign','p'), (True,'ai','p_ai'), (True,'tail','p_tail')]:
            for net in [False, True]:
                f = x.loc[(m,net,phi)]
                cells.append(f'${f[col]:.3f}{tab.stars(f[pv])}$')
        rows.append(' & '.join(cells) + END)
    note = (r'GJR variance. $\bar r_f$ is the mean overnight return accrued between successive closes, in per cent. '
            r'Raw and excess returns are compared on the same dates. The first two pairs give the sign-asymmetric estimates, '
            r'the last two the AI-GARCH-M estimates with reversal at $q=2.5\%$. '
            r'$^{*}$, $^{**}$, $^{***}$ denote two-sided sandwich Wald significance at 10\%, 5\% and 1\%, conditional on the indicators.')
    write(6, 'Raw and excess index returns, 2000--2025', 'l' + 'r'*10, head, rows, note)


if __name__ == '__main__':
    tab_e1()
    tab_e2()
    tab_e3()
    tab_e4()
    tab_e5()
    tab_e6()
