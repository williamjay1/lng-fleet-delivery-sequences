"""Exploratory audit of ordering information and empty programmes.

Run after sequence.py. The optional argument --igu25 PATH checks the
16 public labels transcribed below against the original 2025 roster.
No predictions are fitted on any of the evaluation cohorts.
"""
from collections import Counter
from math import comb
from pathlib import Path
import argparse
import hashlib
import re
import numpy as np
import pandas as pd
from owner_tests import read, save, convolve, tails

KEY = ['target', 'builder', 'owner']
# All eligible plan IDs, in IGU 2025 Appendix 4 order (PDF page, IMO,
# vessel name column). The selection is frozen in forward_lock.csv.
# This is a subset of the full order book, not a census of these issuers.
PRINTED = [
    (148, '9975337', 'Agamemnon'),
    (148, '9995727', 'Alcaios I'),
    (148, '9995739', 'Antaios I'),
    (148, '9975325', 'Archimidis'),
    (149, '9970583', 'Hull 2543'),
    (149, '9997634', 'Hull 2574'),
    (149, '9997658', 'Hull 2575'),
    (150, '9981403', 'Hull 3385'),
    (150, '9981415', 'Hull 3386'),
    (150, '9981427', 'Hull 3387'),
    (150, '9981439', 'Hull 3393'),
    (150, '9981441', 'Hull 3394'),
    (150, '9992880', 'Hull 8204'),
    (150, '9992878', 'Hull 8205'),
    (151, '9972969', 'Jiangnan H2704'),
    (151, '9972971', 'Jiangnan H2705')
]


def verify_plan(path):
    import pymupdf
    assert hashlib.sha256(path.read_bytes()).hexdigest() == read('sources').query("key=='ig25'").original_sha256.item()
    identifiers = set(read('forward_results').imo)
    observed = []
    with pymupdf.open(path) as doc:
        for page in range(146, 156):
            words = doc[page-1].get_text('words')
            for x, y, _, _, imo, *_ in sorted(words, key=lambda x: x[1]):
                if imo in identifiers:
                    text = ' '.join(s for a,b,_,_,s,*_ in words if x-3 <= a < x+500 and abs(y-b) < 3)
                    assert text.startswith(imo+' ') and text.endswith(' 2026')
                    label = re.match(r'^(\d+) (.+?) (?:Capital Gas|Venture Global|Knutsen OAS|Asyad Shipping|ADNOC L&S) ', text)
                    assert label and label[1] == imo
                    observed.append((page, imo, label[2]))
    assert observed == PRINTED
    print('All 16 public labels, IDs and listing positions match IGU 2025.')


def samples():
    m = read('followup').merge(read('owners')[['imo','edition','printed_page','row_on_page','reported_vessel']],
                               on='imo',validate='one_to_one').sort_values(['edition','printed_page','row_on_page'])
    assert (m.edition+1 == m.target).all()
    cap = read('validation_panel').query("status not in ['no_id','repeat','ambiguous']")
    m = m.merge(cap[['imo','m3']], on='imo',validate='one_to_one')
    m['label'] = m.reported_vessel
    a = read('historical')
    h = a.query("source=='IGU'").merge(read('history_flow').query("status=='use'")[['imo','page','row','ship']],
                                      on='imo',validate='one_to_one').sort_values(['target','page','row'])
    h['label'] = h.ship
    t = a.query("source=='Trade'").merge(read('owner_archive').reset_index()[['imo','index','hull','charterer']],
                                        on='imo',validate='one_to_one').sort_values('index')
    t['label'] = t.hull
    f = pd.DataFrame(PRINTED,columns=['page','imo','label']).merge(read('forward_results'), on='imo',validate='one_to_one')
    plan = read('forward_lock').query('eligible==1')
    assert set(plan.provisional_imo.astype(str)) == set(f.imo) == {s[1] for s in PRINTED}
    f['target'], f['owner'], f['builder'] = 2026, f.issuer, f.yard
    f['date'] = f.delivery.str[:7].fillna(f.imo.map(read('otheropen').set_index('imo').date.str[:7]))
    assert f.date.notna().sum() == 15
    assert [len(z) for z in [m,h,t,f]] == [314,49,36,16]
    assert pd.concat([m,h,t,f]).imo.nunique() == 415
    return {'panel':m, 'earlier':h, 'trade':t, 'plan':f}


def number_index(labels, digits):
    # A visible number with common framing. It need not be a legal hull number.
    if labels.isna().any():
        return -2   # label unavailable
    pattern = r'^(.*?)(?<!\d)(\d{' + digits + r'})([a-zA-Z]?)$'
    matches = [re.fullmatch(pattern,s) for s in labels]
    if not all(matches) or len({(m[1],m[3]) for m in matches}) != 1:
        return -1
    numbers = [int(m[2]) for m in matches]
    if len(set(numbers)) < len(labels):
        return -1
    return int(np.argmin(numbers))


def by_group(cohorts):
    rows = []
    for cohort, q in cohorts.items():
        q = q.copy()
        q['calendar'] = 12*(q.date.str[:4].astype(float)-q.target)+q.date.str[5:7].astype(float)
        measures = ['calendar']
        if cohort != 'plan':
            # 18 month starts from January of target year to following June.
            # A missing month has affirmative status through review 18.
            assert (q.loc[q.calendar.isna(),'card']==6).all()
            q['reviews18'] = q.calendar.fillna(18).clip(0,18)
            assert np.array_equal((q.reviews18-12).clip(0,6), q.card)
            measures.extend(['reviews18','card'])
        for (year,builder,owner),g in q.groupby(KEY):
            if len(g)<2:
                continue
            idx = number_index(g.label,'3,5')
            alt = number_index(g.label,'1,5')
            narrow = number_index(g.label,'4')
            low = int(g.imo.astype(int).argmin())
            for metric in measures:
                if g[metric].isna().any():
                    continue
                v = g[metric].to_numpy(dtype=int)
                gaps = v-v.min()
                rows.append(dict(cohort=cohort,metric=metric,target=year,builder=builder,owner=owner,n=len(g),
                    project=int(cohort=='panel' and g.project.max()==1),
                    early=int((g.calendar<1).any()),same_size=int(cohort=='panel' and g.m3.nunique()==1),
                    same_charter=int(cohort=='trade' and g.charterer.notna().all() and g.charterer.nunique()==1),
                    print_ids=' '.join(g.imo),labels=' | '.join(g.label.fillna('missing')),
                    profile=' '.join(map(str,v)),numbered=-1 if idx==-2 else int(idx>=0),
                    numbered_wide=-1 if alt==-2 else int(alt>=0),
                    numbered_four=-1 if narrow==-2 else int(narrow>=0),
                    low_number_slot=idx+1 if idx>=0 else None,low_imo_slot=low+1,
                    varies=int(v.max()>v.min()),first_best=int(gaps[0]==0 and max(gaps)>0),
                    first=gaps[0],uniform=gaps.mean(),imo=gaps[low],number=gaps[idx] if idx>=0 else np.nan,
                    diff_uniform=gaps.mean()-gaps[0],diff_imo=gaps[low]-gaps[0]))
    out = pd.DataFrame(rows)
    seq = read('sequence_tests')
    for (cohort,metric),g in out.groupby(['cohort','metric']):
        if metric=='reviews18' or cohort=='plan':
            continue
        key = cohort if metric=='card' else ('all' if cohort=='panel' else cohort)+'_dates'
        s = seq[seq['sample']==key].iloc[0]
        assert len(g)==s.groups and g.first_best.sum()==s.first_best
        assert np.allclose(g[['first','uniform','imo']].mean(),s[['first','uniform','low_imo']].astype(float))
    save('robust8_groups',out)
    return out


def statistics(g):
    return dict(groups=len(g),ships=g.n.sum(),owners=g.owner.nunique(),builders=g.builder.nunique(),
        varies=g.varies.sum(),first_best=g.first_best.sum(),different_choice=g.low_imo_slot.ne(1).sum(),
        first_earlier=g.diff_imo.gt(0).sum(),imo_earlier=g.diff_imo.lt(0).sum(),
        numbered=g.number.notna().sum(),same_low_number=g.low_number_slot.eq(1).sum(),
        first=g['first'].mean(),uniform=g.uniform.mean(),imo=g.imo.mean(),number=g.number.mean(),
        diff_uniform=g.diff_uniform.mean(),diff_imo=g.diff_imo.mean())


def summarise(out):
    rows = []
    for (cohort,metric),g in out.groupby(['cohort','metric']):
        designs = {'all':g,'disagree':g[g.low_imo_slot.ne(1)]}
        if cohort=='panel':
            designs.update({
                '2018_22': g[g.target<=2022], '2023_25': g[g.target>=2023],
                'exclusions': g[g.project.eq(0)&g.builder.ne('Samsung')],
                'same_capacity': g[g.same_size.eq(1)],
                'exclude_early_groups': g[g.early.eq(0)],
                'exclude_Hyundai': g[g.builder.ne('Hyundai')],
                'no_low_leading_digit':g[~g.print_ids.str.contains(r'\b1\d{6}\b')],
                'wide_definition':g.assign(numbered=g.numbered_wide),
                'four_digits':g.assign(numbered=g.numbered_four)
            })
        if cohort=='trade':
            designs['same_charter'] = g[g.same_charter.eq(1)]
        for design,s in designs.items():
            for value,group in [('all',s), ('yes',s[s.numbered.eq(1)]), ('no',s[s.numbered.eq(0)]),
                                ('unrecorded',s[s.numbered.eq(-1)])]:
                if len(group)==0:
                    continue
                stats = statistics(group)
                if design in ('wide_definition','four_digits'):
                    # Alternative definitions change strata only.
                    for k in ('numbered','same_low_number','number'):
                        stats[k] = None
                rows.append(dict(cohort=cohort,metric=metric,design=design,visible=value,**stats))
    s = pd.DataFrame(rows)
    save('robust8_summary',s)
    print(s.query("metric=='calendar' and (design=='all' or (design=='same_charter' and visible=='all'))")
           .round(4).to_string(index=False))


def uncertainty(out):
    # Sample the original roster owner labels, retaining all target years
    # and builders for that label. Draws are descriptive sensitivity ranges.
    seed, reps = 20261225, 20000
    y = out.query("metric=='calendar' and cohort=='panel'")
    rows = []
    for case,g in [('all',y),('yes',y[y.numbered==1]),('no',y[y.numbered==0])]:
        z = g.groupby('owner')[['diff_uniform','diff_imo']].agg(['sum','count'])
        rng = np.random.default_rng(seed)
        w = rng.multinomial(len(z), np.ones(len(z))/len(z),size=reps)
        for key in ['diff_uniform','diff_imo']:
            totals = z[key]['sum'].to_numpy()
            n = z[key]['count'].to_numpy()
            draws = (w @ totals)/(w @ n)
            lo,hi = np.quantile(draws,[.025,.975])
            checks = {}
            for var in ['owner','builder','target']:
                block = g.groupby(var)[key].agg(['sum','count'])
                vals = (totals.sum()-block['sum'])/(n.sum()-block['count'])
                checks.update({var+'_blocks':len(block),var+'_omit_min':vals.min(),var+'_omit_max':vals.max()})
            rows.append(dict(visible=case,contrast=key,groups=len(g),mean=g[key].mean(),
                             seed=seed,draws=reps,owner_p025=lo,owner_p975=hi,**checks))
    # A common set of draws preserves owner overlap across formats.
    z = y.groupby(['owner','numbered'])[['diff_uniform','diff_imo']].agg(['sum','count']).unstack(fill_value=0)
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(z), np.ones(len(z))/len(z),size=reps)
    for key in ['diff_uniform','diff_imo']:
        num = z[key]['sum'].to_numpy()
        den = z[key]['count'].to_numpy()
        assert (w @ den > 0).all()
        draws = np.diff((w @ num)/(w @ den),axis=1).ravel()
        est = np.diff(num.sum(axis=0)/den.sum(axis=0)).item()
        lo,hi = np.quantile(draws,[.025,.975])
        checks = {}
        for var in ['owner','builder','target']:
            blocks = y.groupby([var,'numbered'])[key].agg(['sum','count']).unstack(fill_value=0)
            a,b = blocks['sum'].to_numpy(),blocks['count'].to_numpy()
            vals = np.diff((num.sum(axis=0)-a)/(den.sum(axis=0)-b),axis=1)
            checks.update({var+'_blocks':len(a),var+'_omit_min':vals.min(),var+'_omit_max':vals.max()})
        for case,match in [('yard_year',['builder','target']),('yard_year_size',['builder','target','n']),
                           ('owner',['owner'])]:
            g = y.groupby(match).filter(lambda u:u.numbered.nunique()==2)
            cells = g.groupby(match+['numbered'])[key].mean().unstack()
            delta = cells[1]-cells[0]
            checks.update({case+'_eligible':len(g),case+'_matched':len(delta),case+'_mean':delta.mean(),
                           case+'_positive':int((delta>1e-10).sum())})
        rows.append(dict(visible='yes_minus_no',contrast=key,groups=len(y),mean=est,
                         seed=seed,draws=reps,owner_p025=lo,owner_p975=hi,**checks))
    save('robust8_uncertainty',rows)
    print(pd.DataFrame(rows).round(4).to_string(index=False))


def empties(sizes,late):
    # Exact random allocation of late labels in a single builder and year.
    # Singletons participate in allocation and never count as empty programmes.
    dp = {(0,0):1}
    for size in sizes:
        d = Counter()
        for (used,empty),mass in dp.items():
            for j in range(min(size,late-used)+1):
                d[used+j,empty+int(size>=2 and j==size)] += mass*comb(size,j)
        dp = d
    dist = {k:v for (i,k),v in dp.items() if i==late}
    assert sum(dist.values())==comb(sum(sizes),late)
    return dist


def events(cohorts):
    rows = []
    for cohort,q in cohorts.items():
        if cohort=='plan':
            continue
        choices = {'all':q}
        if cohort=='panel':
            choices.update({'omit_project':q[q.project==0],'omit_Samsung':q[q.builder!='Samsung'],
                            'exclusions':q[(q.builder!='Samsung') & (q.project==0)]})
        for case,z in choices.items():
            assert z.card.eq(0).equals(z.y.eq(1))
            for month in range(1,7):
                groups = empty = informative = 0
                law = {0:1}
                for _,b in z.groupby(['builder','target']):
                    a = b.groupby('owner').card.agg(['size','min'])
                    groups += int((a['size']>=2).sum())
                    empty += int(((a['size']>=2)&(a['min']>=month)).sum())
                    d = empties(sorted(a['size']),int((b.card>=month).sum()))
                    informative += int(len(d)>1)
                    law = convolve(law,d)
                r = tails(law,empty)
                rows.append(dict(cohort=cohort,design=case,review=month,groups=groups,
                                 empty=empty,informative_cells=informative,**r))
    assert len(rows)==36
    for row in rows:
        row['bonferroni36'] = min(1.,row['two']*len(rows))
    save('robust8_events',rows)
    print(pd.DataFrame(rows).query('review==1 or review==6').round(5).to_string(index=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--igu25',type=Path)
    opt = p.parse_args()
    if opt.igu25:
        verify_plan(opt.igu25)
    else:
        cohorts = samples()
        out = by_group(cohorts)
        summarise(out)
        uncertainty(out)
        events(cohorts)

