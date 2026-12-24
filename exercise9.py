"""One-to-one changes of nomination using observed handover sequences.
Cost units are months of interim capacity per changed nomination.
No fee, lost revenue or actual assignment is imputed.
"""
from pathlib import Path
from itertools import combinations
from collections import Counter
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
R=Path(__file__).parent
def read(n):return pd.read_csv(R/(n+'.csv'),keep_default_na=False)
def save(x,n):pd.DataFrame(x).to_csv(R/('exercise9_'+n+'.csv'),float_format='%.12g',index=False,lineterminator='\n')
def groups():
    t=read('robust8_groups').query("metric=='calendar'")
    for a in t.itertuples():
        ids=list(map(int,a.print_ids.split()))
        times=np.array(list(map(int,a.profile.split())))
        assert len(set(ids))==len(times)==a.n
        yield a,ids,times-times.min()

def gains(t,labels,active):
    """Exchange margins under disjoint eligibility classes, latest against earliest."""
    A=set(active)
    margins=[]; standalone=[]
    for c in sorted(set(labels)):
        J=[i for i,x in enumerate(labels) if c==x]
        used=sorted((int(t[i]) for i in J if i in A),reverse=True)
        spare=sorted(int(t[i]) for i in J if i not in A)
        margins.extend(x-y for x,y in zip(used,spare) if x>y)
        first=min(t[J])
        standalone.extend(int(x-first) for x in used if x>first)
    return margins,standalone

def check(t,labels,active,h):
    idx=np.array(active);x=np.array(labels)
    cost=t[None,:]+h*(idx[:,None]!=np.arange(len(t))[None,:])
    cost=np.where(x[idx,None]==x[None,:],cost,np.inf)
    i,j=linear_sum_assignment(cost)
    return t[idx].sum()-cost[i,j].sum()
def val(m,h):return sum(max(v-h,0) for v in m)
def calculate(a,t,labels,scheme):
    rows=[];verified=0
    for q in range(1,len(t)+1):
        bag=Counter();naive=Counter();pos=0;count=0
        for act in combinations(range(len(t)),q):
            m,s=gains(t,labels,act)
            # Check every breakpoint, a noninteger point and the zero cost case.
            for h in sorted({0,0.5,*m,*s}):
                assert abs(check(t,labels,act,h)-val(m,h))<1e-8
                assert val(m,h)<=val(s,h)
                verified+=1
            if act==tuple(range(q)):first=m
            bag.update(m);naive.update(s);pos+=int(bool(m));count+=1
        for h in sorted({0,1,2,3,4,5,6,*bag.keys(),*naive.keys()}):
            gross=val(naive.elements(),h)/count
            net=val(bag.elements(),h)/count
            if q==1:assert abs(gross-net)<1e-8
            if q==len(t):assert net==0
            if h==0:
                # A draw by class exposes a repeat claim on the earliest ship.
                exp=0
                for c in set(labels):
                    ww=sorted(t[i] for i,v in enumerate(labels) if v==c)
                    exp+=q*(sum(ww)/len(ww)-ww[0])*len(ww)/len(t)
                assert abs(gross-exp)<1.e-8
                if q==2:
                    gap=sum((len(x)*(len(x)-1))*(x[1]-x[0]) for x in
                            [sorted(t[i] for i,v in enumerate(labels) if v==c) for c in set(labels)] if len(x)>1)
                    assert abs(gross-net-gap/(len(t)*(len(t)-1)))<1.e-8
            if scheme=='pool' and h==0:
                assert abs(net-(q*t.mean()-sum(sorted(t)[:q])))<1e-8
                assert abs(gross-net-sum(sorted(t)[:q]))<1e-8
            rows.append(dict(cohort=a.cohort,target=a.target,builder=a.builder,owner=a.owner,n=a.n,
              project=a.project,early=a.early,scheme=scheme,q=q,cost=h,sets=count,standalone=gross,
              joint=net,excess=gross-net,first=val(first,h),changes=sum(k for m,k in bag.items() if m>h)/count))
    return rows,verified

def run():
    many=[];verified=0
    for a,ids,t in groups():
        rr,nn=calculate(a,t,['pool']*a.n,'pool');many.extend(rr);verified+=nn
    save(many,'groups')
    df=pd.DataFrame(many);summary=[]
    for nm in ['panel','earlier','trade','plan','panel3','both3','noearly3','panel4','panel2','earlier3','trade3','plan3']:
        for q in [1,2,3,4]:
            z=df[(df.q==q)&(df.cost<=6)]
            if nm in ['panel','earlier','trade','plan']:z=z[z.cohort==nm]
            else:
                co=nm[:-1] if nm[:-1] in ['earlier','trade','plan'] else 'panel'
                z=z[(z.cohort==co)&(z.n>=int(nm[-1]))]
                if nm=='both3':z=z[(z.project==0)&(z.builder!='Samsung')]
                if nm=='noearly3':z=z[z.early==0]
                if nm=='panel2':z=z[z.n==2]
            for h,g in z.groupby('cost'):
                summary.append(dict(sample=nm,q=q,h=h,groups=len(g),ships=g.n.sum(),
                                    opportunities=(g.joint>0).sum(),**{k:g[k].mean() for k in ['standalone','joint','excess','first','changes']}))
    receipts=read('followup').set_index('imo')
    alt=[]
    for a,ids,t in groups():
        if a.cohort!='panel':continue
        for scope in ['two_records','all_available','supplier_groups']:
            v=receipts.loc[ids].copy()
            mask=v.gtt!=''
            if scope=='two_records':mask=v.index.isin([9874454,9874480])
            if scope=='supplier_groups' and not mask.all():continue
            v.loc[mask,'date']=v.loc[mask,'gtt']
            dt=pd.to_datetime(v.date+'-01')
            u=(12*dt.dt.year+dt.dt.month).to_numpy()
            u=u-u.min()
            for q in (1,2):
                if q==2 and len(ids)<3:continue
                for where,waits in [('original',t),('alternative',u)]:
                    alt.append(dict(scope=scope,q=q,source=where,n=len(ids),
                                 standalone=q*waits.mean(),joint=q*waits.mean()-sum(sorted(waits)[:q]),
                                 excess=sum(sorted(waits)[:q]),first=sum(waits[:q])-sum(sorted(waits)[:q])))
    z=pd.DataFrame(alt)
    save(z.groupby(['scope','q','source'],as_index=False).agg(groups=('n','size'),ships=('n','sum'),
          **{k:(k,'mean') for k in ['standalone','joint','excess','first']}),'dates')
    save(summary,'summary')
    a=df.query("cohort=='panel' and n>=3 and cost==0 and q==2")
    rng=np.random.default_rng(20261225)
    unc=[]
    for kind in ['owner','builder','target']:
        gp=a.groupby(kind)[['standalone','joint','excess']].sum();gp['n']=a.groupby(kind).size()
        omit=gp.sum().values-gp.values
        resamp=gp.values[rng.integers(len(gp),size=(20000,len(gp)))].sum(axis=1)
        for k,m in enumerate(['standalone','joint','excess','fraction']):
            stat=lambda x: x[:,k]/x[:,3] if k<3 else x[:,2]/x[:,0]
            vals=stat(omit);draws=stat(resamp)
            unc.append(dict(block=kind,blocks=len(gp),metric=m,low=np.quantile(draws,.025),
                     high=np.quantile(draws,.975),omit_min=vals.min(),omit_max=vals.max()))
    save(unc,'sensitivity')
    print('Independent assignment cost checks',verified)
if __name__=='__main__':run()
