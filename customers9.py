"""Link charter disclosures by IMO. A shared client defines a scenario only."""
from exercise9 import read,groups,gains,val,check,R
from itertools import combinations
import numpy as np
import pandas as pd

def save(rows,name):
    pd.DataFrame(rows).to_csv(R/('customers9_'+name+'.csv'),index=False,float_format='%.12g',lineterminator='\n')
def run():
    x=read('client_links')
    src=read('contract_sources')
    assert set(x.source)<=set(src.key) and set(read('contract_events').source)<=set(src.key)
    assert src.key.is_unique and src.url.str.startswith(('https://','http://')).all()
    assert x.imo.is_unique
    link=x.set_index('imo')
    delivery=read('followup').set_index('imo')
    y=read('hls_schedule')
    y['handover']=delivery.loc[y.imo,'date'].to_numpy()
    y['difference']=[pd.Period(z.handover,freq='M').ordinal-pd.Period(z.planned,freq='M').ordinal for z in y.itertuples()]
    assert sorted(y.difference)==[-1,-1,0,0,0]
    save(y,'schedule')
    service=[]
    for book in ['teekay_service','capital_service']:
        for obs in read(book).itertuples():
            j=obs.imo
            announced=link.loc[j]
            s=obs.charter_start_month if book=='teekay_service' else obs.charter_start_date[:7]
            month=obs.delivery_date[:7]
            assert obs.announcement_date < obs.delivery_date and delivery.loc[j,'date']==month
            assert announced.customer==obs.customer and obs.pre_source==announced.source
            assert obs.service_source in set(src.key)
            gap=pd.Period(s,freq='M').ordinal-pd.Period(month,freq='M').ordinal
            service.append(dict(imo=j,issuer=announced.family,vessel=obs.vessel,customer=obs.customer,
                   announced=obs.announcement_date,delivery=month,start=s,lag=gap,
                   original=announced.source,confirmation=obs.service_source))
    assert len(service)==8 and sum(z['lag']==0 for z in service)==7
    save(service,'starts')
    draws=[];details=[];checks=0
    for a,ids,t in groups():
        if not set(ids)<=set(link.index): continue
        v=link.loc[ids]
        complete=all(v.customer!='')
        early=all(v.basis!='after')
        cls=[s or 'unknown'+str(i) for i,s in enumerate(v.customer)]
        common=dict(cohort=a.cohort,target=a.target,owner=a.owner,builder=a.builder,n=len(t),
             issuer=v.iloc[0].family,complete=int(complete),prior=int(early),clients=len(set(cls)),
             storage=int(9771080 in ids),bareboat=int(9958286 in ids),trade_press=int(bool(set(v.source)&{'w9k1','e9qduo'})))
        alt=t.copy()
        if a.cohort=='panel':
            rec=delivery.loc[ids]
            mm=pd.to_datetime(rec.gtt.where(rec.gtt!='',rec.date)+'-01')
            alt=(12*mm.dt.year+mm.dt.month).to_numpy()
            alt=alt-alt.min()
        for q in (1,2):
            sets=[]
            for act in combinations(range(len(t)),q):
                d=dict(originals=' '.join(str(ids[i]) for i in act),listed=int(act==tuple(range(q))))
                for label,labs in [('pool',['*']*a.n),('client',cls)]:
                    m,s=gains(t,labs,act)
                    for h in sorted({0,.5,*m,*s}):
                        assert abs(check(t,labs,act,h)-val(m,h))<1e-8
                        checks+=1
                    gm,gs=gains(alt,labs,act)
                    assert abs(check(alt,labs,act,0)-sum(gm))<1e-8
                    d['alt_'+label]=sum(gm)
                    d['alt_'+label+'_separate']=sum(gs)
                    d[label]=sum(m);d[label+'_separate']=sum(s)
                    d[label+'_excess']=sum(s)-sum(m)
                    d[label+'_one']=val(m,1)
                d['alt_gain']=d['alt_pool']-d['alt_client']
                d['alt_apparent']=d['alt_pool_separate']-d['alt_client_separate']
                d['alt_missed']=int(d['alt_gain']>0 and d['alt_apparent']==0)
                d['alt_illusory']=int(d['alt_gain']==0 and d['alt_apparent']>0)
                d['gain']=d['pool']-d['client']
                d['apparent']=d['pool_separate']-d['client_separate']
                assert min(d['gain'],d['apparent'])>=0
                d['illusory']=int(d['gain']==0 and d['apparent']>0)
                d['missed']=int(d['gain']>0 and d['apparent']==0)
                d['inflated']=int(d['apparent']>d['gain'])
                if q==1:assert d['gain']==d['apparent']
                sets.append(d)
                draws.append(dict(**common,q=q,**d))
            y=pd.DataFrame(sets)
            if q==2:
                gap=sum((len(j)*(len(j)-1))*(j[1]-j[0]) for j in
                        [sorted(t[i] for i,v in enumerate(cls) if v==c) for c in set(cls)] if len(j)>1)
                assert abs(y.client_excess.mean()-gap/(a.n*(a.n-1)))<1e-9
            details.append(dict(**common,q=q,sets=len(y),**y.drop(columns=['originals','listed']).mean().to_dict(),
                listed_pool=y.pool.iloc[0],listed_client=y.client.iloc[0]))
    save(draws,'draws');save(details,'groups')
    df=pd.DataFrame(details)
    summary=[]
    for q in (1,2):
        f=df[df.q==q]
        panel=f[f.cohort=='panel']
        early=panel[(panel.prior==1)&(panel.complete==1)]
        samples={'prior':early,'other':early[early.issuer!='GasLog'],'all_prior':panel[panel.prior==1],
             'without_storage':early[early.storage==0],'carriers':early[(early.bareboat+early.storage)==0],
             'issuer_only':early[early.trade_press==0],
             'strict':early[(early.bareboat+early.storage+early.trade_press)==0],
             'strict_other':early[(early.bareboat+early.storage+early.trade_press==0)&(early.issuer!='GasLog')],
             'issuer_direct':early[(early.bareboat+early.storage+early.trade_press==0)&~((early.issuer=='NYK')&(early.target==2018))&~((early.issuer=='Knutsen')&(early.target==2023))],
             'late_trim':panel[(panel.prior==0)&~((panel.issuer=='Knutsen')&(panel.target==2024))],
             'late':panel[panel.prior==0],'combined':panel[panel.complete==1],
             'archive':f[f.cohort=='trade'],'later':f[f.cohort=='plan']}
        for fam in sorted(set(early.issuer)):samples['omit_'+fam]=early[early.issuer!=fam]
        for name,u in samples.items():
            for n in [2,3]:
                z=u[u.n>=n]
                if not len(z):continue
                summary.append(dict(sample=name,q=q,min_n=n,groups=len(z),ships=z.n.sum(),families=z.issuer.nunique(),
                    sets=z.sets.sum(),positive=sum(z.gain>1e-9),false_cases=round((z.sets*z.illusory).sum()),
                    alt_missed_cases=round((z.sets*z.alt_missed).sum()),alt_false_cases=round((z.sets*z.alt_illusory).sum()),
                    missed_cases=round((z.sets*z.missed).sum()),
                    **{k:z[k].mean() for k in ['alt_gain','alt_apparent','pool','client','gain','pool_excess','client_excess','apparent',
                    'illusory','missed','inflated','pool_one','client_one','listed_pool','listed_client']}))
    save(summary,'summary')
    print('Charter assignment checks',checks,'links',len(link),'complete membership sets',len(df)//2)
if __name__=='__main__':run()
