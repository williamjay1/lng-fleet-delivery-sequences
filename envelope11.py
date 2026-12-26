"""Exact sensitivity of capped delivery shares to alternative month codings.

Run validation11.py and value11.py first. The three uncertainty sets agree with
validation11_bounds.csv. Report pointwise extrema, not confidence intervals.
For a cumulative cap or the integrated area a single date vector must govern
all 18 months. Each row may attain its extrema under a different vector.
"""
from itertools import product
from math import comb
import numpy as np
import pandas as pd
from validation11 import read, save, months, KEY, CELL

TIME = np.arange(18)
SCENARIOS = [('alternative_months',True,False),
             ('annual_miss_only',False,True),
             ('annual_miss_and_alternatives',True,True)]


def assignments(z,replace,relax):
    choices=[]
    for r in z.itertuples():
        other=set()
        if replace:
            other={int(t) for t in (r.gtt_t,r.card_t,r.knutsen_t) if pd.notna(t)}
        if relax and pd.isna(r.date):
            assert r.m==18
            other.update(range(13,19))
        choices.append([r.m]+sorted(other-{r.m}))
    # The first combination is the original measurement.
    return np.array(list(product(*choices)),dtype=np.int16)


def evaluate(z,d,q,weight):
    n=len(z)
    delivered=d[:,:,None]<=TIME
    K=delivered.sum(axis=1)
    p=K/n
    gap=np.zeros((*K.shape,len(q)))
    area=np.zeros(len(d))
    # Include singleton owners in mixed strata. Conditioning preserves the
    # aggregate number delivered, not the number in any named singleton.
    for ix in z.groupby('owner').indices.values():
        k=len(ix)
        j=delivered[:,ix,:].sum(axis=1)
        payoff=np.minimum(np.arange(k+1)[:,None],k*q)
        law=np.array([[comb(a,b)*comb(n-a,k-b)/comb(n,k) for b in range(k+1)]
                      for a in range(n+1)])
        gap+=(law@payoff)[K]-payoff[j]
        second=p*p+p*(1-p)*(n-k)/(n-1)/k
        area+=k/2*((j/k)**2-second).sum(axis=1)
    curve=gap.sum(axis=1)
    assert np.allclose(area,curve@weight,atol=1.e-10,rtol=0.)
    return np.column_stack((area,curve,gap.reshape(len(d),-1)))


def envelope(z,q,replace,relax):
    # All endpoints are additive across cells. Cell extrema can be attained
    # jointly because allowed codes for a vessel constrain only its own cell.
    weight=(np.r_[q,1.][1:]-np.r_[0.,q][:-1])/2
    total=np.zeros((3,1+len(q)*(1+len(TIME))))
    for _,v in z.groupby(CELL):
        if v.owner.nunique()==1 or v.owner.nunique()==len(v):
            # One owner holds every delivery, or all payoffs are proportional
            # to the number delivered. Both cases have identically zero gap.
            continue
        d=assignments(v,replace,relax)
        f=evaluate(v,d,q,weight)
        total+=np.vstack([f[0],f.min(axis=0),f.max(axis=0)])
    return total.T/len(z)


def run():
    z=read('validation11_dates')
    assert len(z)==z.imo.nunique()==314 and z.date.isna().sum()==22
    assert months(z,z.date).eq(z.m).all()
    for col,name in [('gtt','gtt_t'),('card_month','card_t'),('knutsen_month','knutsen_t')]:
        z[name]=months(z,z[col]).where(z[col].notna())
    q=np.array(sorted({j/n for n in z.groupby(KEY).size() for j in range(1,n)}))
    assert len(q)==23
    grid=[('area',None,None)]+[('cumulative',None,c) for c in q]
    grid+=[('month',t,c) for t in TIME for c in q]
    original=read('value11_results').query("sample=='panel'").iloc[0]
    curve=read('value11_curve').query("sample=='panel' and scale=='share'").sort_values('cap')
    monthly=read('value11_month').sort_values(['month','cap'])
    assert np.allclose(curve.cap,q) and np.allclose(monthly.cap,np.tile(q,len(TIME)))
    original_values=np.r_[original.area,curve.gap,monthly.gap]
    out=[]
    for name,replace,relax in SCENARIOS:
        result=envelope(z,q,replace,relax)
        assert np.allclose(result[:,0],original_values,atol=1.e-10,rtol=0.)
        assert np.all(result[:,1]<=result[:,0]+1.e-10)
        assert np.all(result[:,2]>=result[:,0]-1.e-10)
        for (estimand,t,c),(base,lo,hi) in zip(grid,result):
            out.append(dict(variant=name,estimand=estimand,month=t,cap=c,
                            baseline=base,minimum=lo,maximum=hi,positive=int(lo>1.e-10)))
    save('envelope11',out)
    r=pd.DataFrame(out)
    print(r[(r.estimand=='area')|((r.estimand=='cumulative')&(r.cap==0.5))].to_string(index=False))
    print(r.groupby(['variant','estimand']).agg(points=('positive','size'),
          positive=('positive','sum'),smallest=('minimum','min')).to_string())
    print(r.loc[r.groupby(['variant','estimand']).minimum.idxmin()].to_string(index=False))

if __name__=='__main__':
    run()

