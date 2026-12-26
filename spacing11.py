"""Delivery spacing by reported owner, conditional on visible number distance.
Run from this directory after robust8.py. All differences are cross minus same.
"""
from itertools import combinations
import re
import numpy as np
import pandas as pd
from robust8 import read, samples

BASE = ['target', 'builder', 'site', 'm3', 'prefix', 'suffix']
DESIGNS = {
    'base': [],
    'number_band': ['number_band'],
    'number_exact': ['number_gap'],
    'roster_exact': ['roster_gap'],
    'joint_exact': ['number_gap', 'roster_gap'],
    'number_neighbors': ['number_gap'],
    'roster_neighbors': ['roster_gap'],
}
NBOOT, SEED = 10000, 20261226


def make_pairs(sample, d):
    d = d.copy()
    if sample == 'trade':
        d = d.merge(read('owner_archive')[['imo', 'site']], on='imo', validate='one_to_one')
        d['m3'] = 'unreported'
    else:
        d['site'] = 'pooled'
    assert d[['owner', 'm3', 'site']].notna().all().all()
    # List positions among retained ships in this builder and year (site for Trade).
    d['position'] = d.groupby(BASE[:3]).cumcount()
    month = 12 * (d.date.str[:4].astype(float) - d.target) + d.date.str[5:7].astype(float)
    assert d.loc[month.isna(), 'card'].eq(6).all()
    d['review'] = month.fillna(18).clip(0, 18).astype(int)
    assert d.review.sub(12).clip(0, 6).eq(d.card).all()
    d['known'] = month.notna()
    d[['prefix', 'number', 'suffix']] = d.label.str.extract(r'^(.*?)(?<!\d)(\d{3,5})([a-zA-Z]?)$')
    rows = []
    for key, g in d.groupby(BASE):
        for x, y in combinations(g.itertuples(), 2):
            nd = abs(int(y.number) - int(x.number))
            if nd == 0:
                continue
            # Integer ceiling of log2(distance). Bands end at 1, 2, 4, 8, ...
            rows.append(dict(sample=sample, **dict(zip(BASE, key)), imo1=x.imo, imo2=y.imo,
                             same=int(x.owner == y.owner), number_gap=nd, number_band=1 << (nd-1).bit_length(),
                             roster_gap=y.position-x.position, known=int(x.known and y.known),
                             month1=x.review, month2=y.review, spacing=abs(x.review-y.review)))
    return pd.DataFrame(rows)


def match(pairs, design):
    if design.endswith('_neighbors'):
        pairs = pairs[pairs[design.split('_')[0] + '_gap'] == 1]
    keys = BASE + DESIGNS[design]
    cells = pairs.groupby(keys + ['same']).spacing.agg(['mean', 'size']).unstack('same').dropna()
    cells = cells.reindex(columns=pd.MultiIndex.from_product([['mean', 'size'], [0, 1]])).dropna()
    cells.columns = ['cross', 'same', 'n_cross', 'n_same']
    cells = cells.reset_index()
    cells['difference'] = cells.cross - cells.same
    return cells


def summary(c):
    if c.empty:
        return dict(cells=0, blocks=0)
    # Resample whole builder years. Each sampled copy carries all its matched cells.
    b = c.groupby(['builder', 'target']).difference.agg(['sum', 'size']).to_numpy()
    lo = hi = np.nan
    if len(b) > 1:
        indices = np.random.default_rng(SEED).integers(len(b), size=(NBOOT, len(b)))
        totals = b[indices].sum(axis=1)
        lo, hi = np.quantile(totals[:, 0] / totals[:, 1], [.025, .975])
    return dict(cells=len(c), blocks=len(b), builders=c.builder.nunique(),
                same_pairs=int(c.n_same.sum()), cross_pairs=int(c.n_cross.sum()),
                same=c.same.mean(), cross=c.cross.mean(), difference=c.difference.mean(),
                lower=lo, upper=hi, positive=c.difference.gt(1e-10).sum(),
                tied=c.difference.abs().le(1e-10).sum(), negative=c.difference.lt(-1e-10).sum())


def main():
    pairs, cells, report = [], [], []
    for sample, d in samples().items():
        if sample not in ('panel', 'trade'):
            continue
        p = make_pairs(sample, d)
        pairs.append(p)
        for design in DESIGNS:
            c = match(p, design)
            cells.append(c.assign(sample=sample, design=design))
            runs = {'all': c}
            if design in ('number_exact', 'number_band', 'roster_exact', 'joint_exact'):
                # Preserve the same set of base strata and give each base stratum one vote.
                runs['base_on_support'] = match(p.merge(c[BASE].drop_duplicates(), on=BASE), 'base')
                supported = p.merge(c[BASE + DESIGNS[design]], on=BASE + DESIGNS[design])
                runs['matched_pairs_unadjusted'] = match(supported, 'base')
                runs['matched_base_equal'] = c.groupby(BASE, as_index=False).agg(
                    {'same':'mean', 'cross':'mean', 'difference':'mean', 'n_same':'sum', 'n_cross':'sum'})
            if sample == 'panel':
                runs['2018_22'] = c[c.target <= 2022]
                runs['2023_25'] = c[c.target >= 2023]
                for year in sorted(c.target.unique()):
                    runs['omit_' + str(year)] = c[c.target != year]
                runs['dates_known'] = match(p[p.known == 1], design)
                for builder in sorted(c.builder.unique()):
                    runs['omit_' + builder] = c[c.builder != builder]
            for subset, z in runs.items():
                report.append(dict(sample=sample, design=design, subset=subset, **summary(z)))
    for name, table in [('pairs', pd.concat(pairs)), ('cells', pd.concat(cells)), ('summary', pd.DataFrame(report))]:
        table.to_csv('spacing11_' + name + '.csv', index=False, float_format='%.10g')


if __name__ == '__main__':
    main()

