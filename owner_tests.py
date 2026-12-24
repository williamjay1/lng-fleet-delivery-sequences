"""Exact conditional comparisons of actual delivery counts. Run from this directory."""
from pathlib import Path
from math import comb,prod
import pandas as pd
import numpy as np
from collections import defaultdict, Counter
from functools import lru_cache
from itertools import product
R=Path(__file__).resolve().parent
def read(n):return pd.read_csv(R/(n+'.csv'),dtype={'imo':str})
def save(n,d):
    pd.DataFrame(d).to_csv(R/(n+'.csv'),index=False,float_format='%.12g',lineterminator='\n')
def sample():
    p=read('validation_panel')
    p=p[~p.status.isin(['no_id','repeat','ambiguous'])]
    a=p.merge(read('owners'),on=['imo','edition'],validate='one_to_one')
    assert len(a)==331 and a.imo.is_unique and a.y.count()==323
    a=a[a.owner.notna()&(a.owner!='european owner')].copy()
    assert len(a)==317 and a.y.count()==314
    return a
def convolve(A,B):
    C=Counter()
    for x,n in A.items():
        for y,k in B.items():C[x+y]+=n*k
    return C
@lru_cache(None)
def law(sizes,k,t):
    # Margin count vector. Condition on exactly k labels taking value 1.
    # Every allocation at the ship level has equal weight under the null.
    dp={(0,0):1}
    for size in sizes:
        d=defaultdict(int)
        for (u,v),f in dp.items():
            for j in range(min(size,k-u)+1):
                value=[j*(size-j),comb(size-j,2),comb(j,2),(size-1)*(size-j)][t]
                d[u+j,v+value]+=f*comb(size,j)
        dp=d
    out={v:f for (u,v),f in dp.items() if u==k}
    assert sum(out.values())==comb(sum(sizes),k)
    return out
def tails(p,x):
    den=sum(p.values());num=sum(i*j for i,j in p.items())
    def q(t):
        a=0
        for i in sorted(p):
            a+=p[i]
            if a*1000>=den*t:return i
    return dict(mean=num/den,lo=q(25),hi=q(975),lower=sum(j for i,j in p.items() if i<=x)/den,
                upper=sum(j for i,j in p.items() if i>=x)/den,
                two=sum(j for i,j in p.items() if abs(i*den-num)>=abs(x*den-num))/den)
def calc(a,name,cond=('target','builder'),key=('target','builder','owner'),full=False,listing=None):
    assert set(cond)<=set(key) and a.y.notna().all()
    # Graph edges = unordered within-group pairs. Graph does not change under permutation.
    row=dict(design=name,ships=len(a),success=int(a.y.sum()),groups=0,repeat_ships=0,pairs=0,informative=0,strata=0,informative_pairs=0,
             mixed=0,neither=0,both=0,four=0,four_n=0,four_none=0,four_all=0,four_all_ref=0.,four_no_ref=0.,repeat_all=0,repeat_none=0)
    laws=[{0:1} for i in range(4)]
    for keys,u in a.groupby(list(cond)):
        N=len(u);K=int(u.y.sum())
        groups=u.groupby(list(key)).y.agg(['size','sum'])
        sizes=tuple(sorted(map(int,groups['size'])))
        if max(sizes)<2:continue
        row['strata']+=1
        for t in range(4 if full else 2):
            z=law(sizes,K,t)
            laws[t]=convolve(laws[t],z)
            if t==0:
                row['informative']+=int(len(z)>1)
                row['informative_pairs']+=int(len(z)>1)*sum(comb(n,2) for n in sizes)
        for g,v in groups.iterrows():
            n,k=int(v['size']),int(v['sum'])
            if n<2:continue
            cnt=comb(n,2)
            both,neither=comb(k,2),comb(n-k,2)
            row['groups']+=1;row['repeat_ships']+=n;row['pairs']+=cnt
            row['repeat_all']+=int(k==n);row['repeat_none']+=int(k==0)
            row['mixed']+=k*(n-k);row['neither']+=neither;row['both']+=both
            if n>=4:
                row['four']+=1;row['four_n']+=n;row['four_none']+=int(k==0);row['four_all']+=int(k==n)
                row['four_all_ref']+=comb(K,n)/comb(N,n);row['four_no_ref']+=comb(N-K,n)/comb(N,n)
            if listing is not None:
                listing.append(dict(design=name,**dict(zip(key,g)),ships=n,by=k,miss=n-k,matched_n=N,matched_by=K,pairs=cnt,mixed=k*(n-k),
                                    mixed_ref=cnt*K*(N-K)/comb(N,2),neither=neither,neither_ref=cnt*comb(N-K,2)/comb(N,2),
                                    all_ref=comb(K,n)/comb(N,n),none_ref=comb(N-K,n)/comb(N,n)))
    assert row['pairs']==sum(row[z] for z in ('neither','mixed','both'))
    row['W']=row['mixed']+2*row['neither']
    for t,lab in enumerate(['mixed','neither','both','W'] if full else ['mixed','neither']):
        stat=tails(laws[t],row[lab])
        row.update({lab+'_'+i:v for i,v in stat.items()})
    row['rate']=row['mixed']/row['pairs'] if row['pairs'] else None
    row['rate_ref']=row['mixed_mean']/row['pairs'] if row['pairs'] else None
    row['gap']=row['rate']-row['rate_ref'] if row['pairs'] else None
    return row
def run():
    base=sample();p=base[base.y.notna()].copy();p['y']=p.y.astype(int)
    a=read('owner_archive').dropna(subset=['owner','y'])
    assert not set(a.imo)&set(base.imo)
    a['y']=a.y.astype(int)
    rows=[];items=[];sensitivity=[]
    def add(d,tag,ctr=('target','builder'),key=('target','builder','owner'),keep=False):
        rows.append(calc(d,tag,ctr,key,True,items if keep else None))
    add(p,'main',keep=True)
    add(p,'year',('target',))
    add(p,'capacity',('target','builder','m3'),('target','builder','m3','owner'),True)
    add(p,'year_capacity',('target','m3'),('target','builder','m3','owner'))
    add(p,'printed_yard',('target','reported_builder'),('target','reported_builder','owner'))
    add(p.assign(block=p.groupby(['target','builder','owner']).y.transform('size')), 'size_match',('target','builder','block'),('target','builder','block','owner'))
    for s,x in [('early',p.target<=2022),('late',p.target>=2023),('no172600',p.m3!=172600),('common',p.common==1),
                ('measured_year',p.delivery.notna()|p.active.notna()),('as_of_2021',p.target<=2021)]:
        add(p[x],s)
    # Omit singleton owners from the pool of ships available for reshuffling.
    add(p[p.groupby(['target','builder','owner']).y.transform('size')>1],'repeat_only')
    add(a,'archive_site',('target','site'),('target','site','owner'),True)
    add(a,'archive_builder',keep=True)
    add(a,'archive_year',('target',),('target','site','owner'))
    # Alternative endpoints, not extra vessels. Presence in GIIGNL annual delivery lists,
    # and later appearance with a more distant target in the next IGU book.
    for tag,q in [('delivery_lists',p[p.target>=2019]),('lists_recent',p[p.target>=2023]),('relisted',p[p.target>=2022])]:
        z=q.copy()
        z['y']=z.later.isna().astype(int) if tag=='relisted' else (z.delivery<=z.target).astype(int)
        add(z,tag)
    for yr,u in p.groupby('target'):add(u,'year_'+str(yr))
    for j in ['target','builder','owner']:
        for g in sorted(p[j].unique()):
            sensitivity.append(calc(p[p[j]!=g],'drop_'+j+'_'+str(g)))
    for v in product([0,1],repeat=int(base.y.isna().sum())):
        z=base.copy();z.loc[z.y.isna(),'y']=list(v)
        sensitivity.append(calc(z,'resolve_'+''.join(map(str,v))))
    for i,rec in p.iterrows():
        z=p.copy();z.loc[i,'y']=1-rec.y
        sensitivity.append(calc(z,'flip_'+str(rec.imo)))
    save('owner_tests',rows);save('owner_groups',items);save('owner_checks',sensitivity)
    d=pd.DataFrame(rows)
    print(d[['design','ships','groups','repeat_ships','pairs','mixed','mixed_mean','rate','rate_ref','mixed_two','neither','neither_mean','neither_two']].round(5).to_string(index=False))
if __name__=='__main__':run()
