"""Month, linkage and grouping sensitivity for the programme span.

Run python -B validation11.py in this directory. Uses frozen transcriptions only.
Checks record joins and coding. The same vessel remeasured from another source
is not a new observation, and documentary sources can share upstream records.
The analytical expectation uses ranks within a builder family and target year.
In a sensitivity subset, eligibility and this expectation are always recomputed.
"""
from itertools import product
from math import comb
from urllib.parse import urlparse
import numpy as np
import pandas as pd
from owner_tests import read, save
from robust8 import samples

CELL = ['target','builder']
KEY = CELL + ['owner']


def months(z, dates, start=0, stop=18):
    """January in target year = 1. Unknown delivery with later status is capped."""
    t = pd.to_datetime(dates.str.slice(0,7),format='%Y-%m')
    return (12*(t.dt.year-z.target)+t.dt.month).fillna(stop).clip(start,stop).astype(int)


def site_label(z):
    return z.str.replace('HD ', '', regex=False)


def coeff(n,k):
    # Rank j (0 to n-1) has C(j,k-1) subsets as maximum and C(n-1-j,k-1)
    # as minimum. Ranking tied observations in any order gives the same mean.
    return np.array([(comb(j,k-1)-comb(n-1-j,k-1))/comb(n,k) for j in range(n)])


def cells(z):
    for _,v in z.groupby(CELL):
        if v.owner.nunique()<2:
            continue
        groups = [i for i in v.groupby('owner').indices.values() if len(i)>1]
        if groups:
            yield v,groups


def estimate(z,cohort,label):
    values = []
    strata = eligible = grouped = 0
    for v,groups in cells(z):
        d = v.m.to_numpy()
        strata += 1
        eligible += len(v)
        for i in groups:
            grouped += len(i)
            values.append((np.ptp(d[i]),np.sort(d) @ coeff(len(d),len(i))))
    obs,ref = np.mean(values,axis=0)
    return dict(cohort=cohort,variant=label,ships=len(z),eligible_ships=eligible,
                group_ships=grouped,strata=strata,groups=len(values),
                observed=obs,expected=ref,expected_minus_observed=ref-obs)


def bounds(z,label,versions,open_status=False):
    """Exact sensitivity envelope. A common configuration is used for both terms.

    Enumerate combinations within strata, then sum each stratum's extrema.
    For the stress test, retain only the annual miss of each undated ship,
    admitting each month from January through the cap in the following year.
    This relaxes the documented status. These are possible codes, not new dates.
    """
    lo = hi = 0.
    variable = count = 0
    for v,groups in cells(z):
        choices=[]
        for r in v.itertuples():
            allowed = {r.m}
            for series in versions:
                if pd.notna(series.loc[r.Index]):
                    allowed.add(int(series.loc[r.Index]))
            if open_status and pd.isna(r.date):
                assert r.y==0
                allowed.update(range(13,19))
            choices.append(sorted(allowed))
            variable += int(len(allowed)>1)
        d = np.array(list(product(*choices)),dtype=int)
        weight = np.sum([coeff(len(v),len(i)) for i in groups],axis=0)
        gap = np.sort(d,axis=1) @ weight - sum(np.ptp(d[:,i],axis=1) for i in groups)
        count += len(groups)
        lo += gap.min()
        hi += gap.max()
    return dict(variant=label,groups=count,variable_ships_in_eligible_strata=variable,
                min_expected_minus_observed=lo/count,max_expected_minus_observed=hi/count)


def check_status(z):
    h = read('hanwha')
    assert h.status.eq('reported_undelivered').all()
    o = read('other').query("status=='on_order'")
    ice = read('ice_status')
    ice = ice[ice.delivery_month.isna()].copy()
    ice['evidence'] = ice.hull.map({42:'named_with_project_count',43:'remaining_two',44:'remaining_two'}).fillna('reduced_series')
    parts=[]
    for frame,field,kind in [(h,'status_date','reported_undelivered'),
                             (o,'on_order_update','on_order'),(ice,'as_of',None)]:
        item = frame[['imo','status',field]].rename(columns={field:'source_status'}).copy()
        item['evidence'] = frame.evidence if kind is None else kind
        parts.append(item)
    t = z[z.date.isna()][KEY+['imo','y','later_status','basis']].merge(
        pd.concat(parts),on='imo',how='outer',validate='one_to_one',indicator=True)
    assert len(t)==22 and t._merge.eq('both').all() and t.y.eq(0).all()
    assert t.later_status.eq(t.source_status).all()
    assert (t.source_status.str[:7] > (t.target+1).astype(str)+'-06').all()
    t['eligible_stratum']=t.imo.isin(set.union(*(set(v.imo) for v,_ in cells(z)))).astype(int)
    assert t.eligible_stratum.sum()==14
    save('validation11_status',t.drop(columns='_merge'))
    return h


def check_months(z):
    # Match each observed month to the selected source field by IMO.
    parts=[]
    for basis,field in [('othersuccess','date'),('hanmonths','date'),('hancross','date'),
                        ('othermonths','date'),('othercross','date'),('icemonths','date'),
                        ('other','delivery_date'),('ice_status','delivery_month'),
                        ('owner_late','receipt_date'),('receipt_additions','date_or_period')]:
        table = read(basis)
        if basis=='receipt_additions':
            table=table[table.event=='delivery']
        item = table[['imo',field]].dropna().rename(columns={field:'original'}).copy()
        item['basis']=basis
        item['source_family']=table.url.map(lambda s:urlparse(s).netloc) if 'url' in table else basis
        if basis=='other':
            assert set(table.loc[table.delivery_date.notna(),'source'])=={'OT2643'}
            item['source_family']='system.new-vessels.com'
        parts.append(item)
    # I04: December 2025 handover of Kosygin, identified by I05.
    parts.append(pd.DataFrame([dict(imo='9904546',basis='I04',original='2025-12',source_family='I04')]))
    x=z[z.date.notna()].merge(pd.concat(parts),on=['basis','imo'],how='left',validate='one_to_one')
    assert len(x)==292 and x.date.eq(x.original.str[:7]).all()
    return x.set_index('imo').source_family


def by_year(z):
    # Summaries over all multi-ship groups, including single-owner strata.
    w=z.assign(early=z.date.str[:4].fillna('9999').astype(int)<z.target)
    g=w.groupby(KEY).agg(n=('imo','size'),first=('m','min'),last=('m','max'),
                         early=('early','sum'),by=('y','min')).query('n>=2 and by==1').copy()
    assert len(g)==59 and g['last'].le(12).all()
    stats=[]
    for name,q in [('by_year_end',g),('all_delivered_in_target_year',g[g.early==0]),
                   ('including_prior_year',g[g.early>0])]:
        d=q['last']-q['first']
        stats.append(dict(variant=name,groups=len(q),ships=q.n.sum(),prior_ships=q.early.sum(),
                          median=d.median(),mean=d.mean(),at_least3=(d>=3).sum(),
                          at_least6=(d>=6).sum(),started_by_june=(q['first']<=6).sum(),
                          partial_in_june=((q['first']<=6)&(q['last']>6)).sum()))
    save('validation11_annual',stats)
    return w.early


def supplemental(z,alt):
    dates=z.imo.map(alt)
    m=months(z,dates).where(dates.notna())
    return m, z.assign(m=m.fillna(z.m).astype(int))


def run():
    data=samples()
    out=[]
    for name in ['panel','earlier','trade']:
        z=data[name].copy().reset_index(drop=True)
        z['m']=months(z,z.date)
        def record(label,frame):
            out.append(estimate(frame,name,label))
        record('base',z)
        record('cap12',z.assign(m=months(z,z.date,stop=12)))
        if name!='trade':
            card=read('han_card_check').set_index('imo')
            assert z.loc[z.imo.isin(card.index),'date'].eq(z.imo.map(card.selected).dropna().str[:7]).all()
            cm,cz=supplemental(z,card.card_delivered)
            record('alternative_card_months',cz)
        if name=='earlier':
            record('omit_disputed_year',z[z.imo!='9737187'])
            continue
        g=read('gtt').query("matched==1")
        g=g[g.cohort==('archive' if name=='trade' else 'panel')]
        if name=='panel':
            g=g[g.owner_sample==1]
        assert g.data_row.is_unique and g.imo.is_unique and g.imo.isin(z.imo).all()
        g=g.set_index('imo')
        gm,gz=supplemental(z,g.gtt_month)
        record('supplier_if_matched',gz)
        matched=z.imo.isin(g.index)
        agree=z.date.eq(z.imo.map(g.gtt_month))
        record('omit_supplier_conflicts',z[~matched|agree])
        if name=='trade':
            assert matched.sum()==18 and agree.sum()==16
            sites=read('owner_archive').set_index('imo').site
            assert z.imo.isin(sites.index).all()
            record('archive_sites',z.assign(builder=z.imo.map(sites)))
            continue
        assert matched.sum()==172 and agree.sum()==162 and z.gtt.fillna('').eq(z.imo.map(g.gtt_month).fillna('')).all()
        assert z.y.eq((z.m<=12).astype(int)).all()
        h=check_status(z)
        source=check_months(z)
        early=by_year(z)
        assert early.sum()==17
        record('supplier_only',gz[matched])
        record('supplier_agreement_only',z[agree])
        record('exact_month_available',z[z.date.notna()])
        record('retain_pre_target_months',z.assign(m=months(z,z.date,start=None)))
        record('remove_prior_deliveries',z[~early])
        record('remove_ice_project',z[z.project==0])
        record('remove_undated_programmes',z[z.groupby(KEY).date.transform('count')==z.groupby(KEY).imo.transform('size')])
        record('trenz_only',z[z.imo.map(source)=='system.new-vessels.com'])
        record('omit_hyundai',z[z.builder!='Hyundai'])
        # GTT supplies subbuilder labels for 72 Hyundai ships. Never impute
        # an unknown subbuilder. First compare on the identical retained sample.
        keep=z.builder.ne('Hyundai')|matched
        sites=site_label(z.imo.map(g.gtt_builder))
        assert sites[z.builder.eq('Hyundai')].value_counts().to_dict()=={'HHI':44,'HSHI':28}
        site_z=z.assign(builder=z.builder.where(z.builder.ne('Hyundai'),sites))
        record('hyundai_identified_pooled',z[keep])
        record('hyundai_identified_split',site_z[keep])
        record('supplier_only_split',site_z[matched].assign(m=gz.m[matched]))
        orig=h.set_index('imo').original_order_group.str.casefold()
        changed=z.imo.map(orig).fillna(z.owner)
        assert set(z.loc[changed!=z.owner,'imo'])=={'9918028'}
        record('original_order_hanwha',z.assign(owner=changed))
        owners=read('owners').set_index('imo').reported_owner
        raw=z.imo.map(owners)
        assert raw.str.casefold().str.split().str.join(' ').eq(z.owner).all()
        record('printed_owner_case_sensitive',z.assign(owner=raw))
        compound=z.owner.str.contains(r',|/|\bjv\b|\bconsortium\b',regex=True)
        record('omit_explicit_joint_labels',z[~compound])
        # e9K, Knutsen Group investor presentation p. 77, dated entries for
        # hulls 8180, 3380, 3381 and 3382. Use only reported delivery months.
        alt=pd.Series({'9969388':'2025-06','9975507':'2025-06','9975519':'2025-06','9981374':'2025-08'})
        assert z.imo.isin(alt.index).sum()==4
        km,kz=supplemental(z,alt)
        record('knutsen_dated',kz)
        audit=z[KEY+['imo','basis','date','m','gtt']].copy()
        audit['source_family']=z.imo.map(source)
        audit['gtt_builder']=z.imo.map(g.gtt_builder)
        audit['gtt_agrees']=np.where(matched,agree.astype(int),np.nan)
        audit['card_month']=z.imo.map(card.card_delivered).str[:7]
        audit['knutsen_month']=z.imo.map(alt)
        audit['prior_year']=early.astype(int)
        save('validation11_dates',audit)
        b=[bounds(z,'alternative_months',[gm,cm,km]),
           bounds(z,'annual_miss_only',[],True),
           bounds(z,'annual_miss_and_alternatives',[gm,cm,km],True)]
        save('validation11_bounds',b)
    assert out[0]['groups']==84
    save('validation11',out)
    print(pd.DataFrame(out).to_string(index=False))
    for fn in ['validation11_annual','validation11_bounds']:
        print(read(fn).to_string(index=False))

if __name__=='__main__':
    run()

