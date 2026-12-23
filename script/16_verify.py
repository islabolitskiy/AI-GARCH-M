"""Checks on Tables 1--4 and E1--E8. Run after generating the tables."""
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from garchm import IX, Data, filt, simulate, spec

t = import_module('09_tables')
e = import_module('15_tables')
M = t.MARKETS


def cw(y, m0, m1):
    # Equivalent expression for the Clark--West differential.
    return nw_test(2 * (y - m0) * (m1 - m0))


def nw_test(x):
    u = x - x.mean()
    v = np.mean(u ** 2)
    for j in range(1, 6):
        v += 2 * (1 - j / 6) * np.sum(u[j:] * u[:-j]) / len(x)
    return norm.sf(x.mean() / np.sqrt(v / len(x)))


def check_oos():
    for v in t.VARS:
        df = pd.read_csv(f'results/cw_{v}.csv').set_index(['index','model','drop'])
        dif = {(j,drop): {} for j in (1,2) for drop in (False,True)}
        for m in M:
            a = t.load(f'results/reversal_{m}_{v}.pkl')
            old = t.load(f'results/oos_{m}.pkl')
            assert np.array_equal(a['dates'], old['dates'][old['s0']:])
            assert np.allclose(a['y'], old['r'][old['s0']:], atol=1e-12, rtol=0)
            for drop in (False,True):
                keep = pd.DatetimeIndex(a['dates']).year != 2020 if drop else slice(None)
                y, f = a['y'][keep], a['F'][keep]
                for j in (1,2):
                    x = df.loc[(m,j,drop)]
                    p = cw(y, f[:,j-1], f[:,j])
                    delta = 2 * (y-f[:,j-1]) * (f[:,j]-f[:,j-1]) / np.var(y)
                    dif[j,drop][m] = pd.Series(delta, index=pd.DatetimeIndex(a['dates'])[keep])
                    r2 = 100 * (1 - np.mean((y-f[:,j])**2) / np.mean((y-f[:,j-1])**2))
                    assert abs(x.p - p) < 1e-9 and abs(x.r2 - r2) < 1e-9 and x.N == len(y)
        for (j,drop), series in dif.items():
            panel = pd.DataFrame(series).sort_index()
            for key, markets in [('all', M), ('exUS', M[4:])]:
                x = panel[markets].mean(axis=1).dropna().values
                row = df.loc[(key,j,drop)]
                assert row.N == len(x) and abs(nw_test(x)-row.p) < 1e-9
        assert np.isfinite(df.p).all()


def check_downside():
    a = pd.read_csv('results/downside.csv')
    assert len(a) == 55 and np.isfinite(a[['b','se','wald','LR','boot']]).all().all()
    assert np.allclose(2 * norm.sf(abs(a.b/a.se)), a.wald)
    for (v,k), block in a.groupby(['var','model']):
        _, g, pb, d = e.draw_stats(v,k)
        assert np.allclose(block.boot,pb)
        assert np.allclose(block.LR,2*(d['obs'][:,2]-d['obs'][:,3]))
        assert block['index'].tolist() == d['markets']
    for k in ('base','phi'):
        x = a[(a['var']=='gjr') & (a.model==k)]
        print(k, 'positive', sum(x.b>0), 'positive Wald',sum((x.b>0)&(x.wald<.05)),
              'positive bootstrap',sum((x.b>0)&(x.boot<.05)))
    panel = {v:t.panel_boot(v) for v in t.VARS}
    T2, T3 = [Path(f'../tables/tab{i}.tex').read_text().splitlines() for i in (2,3)]
    lines = [s for s in T2 if any(f' & {v} & $' in s for v in t.VNAME.values())]
    assert len(lines)==9
    for i,m in enumerate(M):
        row = next(s for s in T3 if s.startswith(t.MNAME[m]+' & '))
        for j,v in enumerate(t.VARS):
            p = panel[v]['p'][i]
            assert f'$({p:.3f})$' in row
            if i<3:
                assert f'${p:.3f}$' == lines[3*i+j].split(' & ')[7]
    print('sup-LR rejections', [sum(panel[v]['p']<.05) for v in t.VARS])


def check_fixed_q():
    a=pd.read_csv('results/stability.csv')
    assert len(a)==480 and not a.duplicated(['index','var','phi','q']).any()
    assert np.allclose(a.p_ai,2*norm.sf(abs(a.ai/a.se_ai)))
    for m in M:
        E=t.load(f'results/estimates_{m}.pkl')
        for v in t.VARS:
            for q,key in [(.025,'ai025'),(.05,'ai05')]:
                f=E['fam'][v][key]
                z=a[(a['index']==m)&(a['var']==v)&(~a.phi)&(a.q==q)].iloc[0]
                assert abs(z.ai-f['p'][IX['l2']])<1e-5
                assert abs(z['tail']-f['p'][IX['lk']])<1e-5
    r=pd.read_csv('results/excess.csv')
    assert len(r)==68 and r['index'].nunique()==17
    assert (r.groupby('index')['T'].nunique()==1).all()
    y=r[r.phi].pivot(index='index',columns='net',values='sign')
    print('mean absolute change with reversal',abs(y[True]-y[False]).mean())



def check_asymmetric_filter():
    rng=np.random.default_rng(32)
    p=np.array([.01,0,.01,.03,0,-.04,.08,.02,.03,.1,.89])
    d=Data(rng.normal(size=1000))
    fixed=((d.r<0).astype(float),np.zeros(d.T))
    o=filt(d,p,vtype=2,frozen=fixed,want=('path','grad'))
    for i in spec('sign','gjr',['phi','phi_neg']).idx:
        h=np.eye(len(p))[i]*1e-7
        f=lambda v:filt(d,v,vtype=2,frozen=fixed)['nll']
        np.testing.assert_allclose((f(p+h)-f(p-h))/2e-7,o['grad'][i],rtol=1e-5,atol=3e-5)
    r,s,e=simulate(d.r,p,vtype=2)
    np.testing.assert_allclose(r[1:]-e[1:],p[0]+(p[2]+p[3]*(e[:-1]<0))*s[:-1]+np.where(e[:-1]<0,p[6],p[5])*e[:-1],atol=1e-12)
    p[6]=p[5]
    f=filt(d,p,vtype=2,frozen=fixed,want=('path',))
    r=simulate(d.r,p,vtype=2)[0]
    p[6]=0
    np.testing.assert_allclose(f['e'],filt(d,p,vtype=0,frozen=fixed,want=('path',))['e'])
    np.testing.assert_allclose(r,simulate(d.r,p,vtype=0)[0])
    print('Gradient, simulation, nesting OK')


def check_table1():
    models = t.load('results/estimates_SPX.pkl')['fam']
    table = Path('../tables/tab1.tex').read_text()
    assert t.table1({'fam': models}).strip() == table.strip()
    for variance in t.VARS:
        for name in ('sign', 'ai025', 'ai05'):
            f = models[variance][name]
            count = len(f['spec'].free) + int(name != 'sign')
            assert abs(t.table1_aic(f, name) - 2*(count + f['nll'])) < 1e-8


def check_reversal():
    a = pd.read_csv('results/reversal_checks.csv')
    joint = pd.read_csv('results/reversal_joint.csv')
    assert len(a) == 80 and len(joint) == 12
    for kind in ('phi', 'first', 'asym', 'both'):
        group = a[a.model == kind]
        assert group['index'].tolist() == M
        obs, G, pb, d = e.draw_stats('gjr', kind)
        np.testing.assert_allclose(group.boot, pb)
        np.testing.assert_allclose(group.lambda2, d['obs'][:,1])
        if kind in ('asym', 'both'):
            assert group.p_equal.between(0,1).all()
        for row in joint[joint.model == kind].itertuples():
            i = 4 if row.ex_US else 0
            def stat(x):
                y = x[..., i:]
                if row.test == 'J':
                    return np.sum(np.square(y), axis=-1)
                return y.mean(axis=-1)*np.sqrt(y.shape[-1])
            assert abs(row.stat-stat(obs)) < 1e-9
            assert abs(row.boot-(1+sum(stat(G)>=stat(obs)))/1000) < 1e-10
    old = pd.read_csv('results/downside.csv')
    old = old[(old['var']=='gjr') & (old.model=='phi')]
    np.testing.assert_allclose(a[a.model=='phi'].lambda2, old.b, atol=1e-5)
    np.testing.assert_allclose(a[a.model=='phi'].boot, old.boot)
    print('Table E7 matches E2 and the 999 joint bootstrap draws')



def check_joint():
    tests = import_module('18_joint_reversal')
    table = import_module('19_joint_table')
    csv = pd.read_csv('results/joint_tests.csv')
    assert len(csv) == 12
    for var,B in tests.DRAWS.items():
        for key,q in tests.LEVELS.items():
            obj = t.load(f'results/joint_{var}_{key}.pkl')
            summary = table.result(var,key)
            # Sum across markets at common q before maximizing, even under H0.
            def pooled(values):
                return max(map(sum, zip(*values)))
            obs = pooled(obj['obs'])
            exceed = sum(pooled(values) >= obs for values in obj['draws'].values())
            group = csv[(csv.variance == var) & csv.reversal & (csv.test == summary['test'])]
            if q is not None:
                group = group[group.q == q]
            assert len(group)==1
            row = group.iloc[0]
            assert row.B == B and abs(row.statistic - obs) < 1e-8
            assert row.exceed == exceed and abs(row.p - (1+exceed)/(1+B)) < 1e-12
            assert np.isclose(row.q, summary['q'])
            for p1, p0, k, T in obj['params']:
                assert p1[IX['phi']] == 0 and p1[IX['lk']] == p1[IX['l2']] == 0
                assert p0[IX['lk' if q is None else 'l2']] == 0
                assert np.isfinite(p0).all() and k < 0
    print('Table E8 checked against all joint draws')


if __name__ == '__main__':
    check_joint()
    check_asymmetric_filter()
    check_table1()
    check_reversal()
    check_oos()
    check_downside()
    check_fixed_q()
    print('Checks passed')
