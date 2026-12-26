"""Monthly delivery states. Run in the replication directory after robust8.
Every simulated allocation reassigns the entire arrival history of a ship.
"""
from robust8 import read,save,samples
import pandas as pd
import numpy as np
from math import comb
from itertools import combinations
B = 30000
SEED = 61126

def prepare(q):
    q=q.copy()
    dt=12*(q.date.str[:4].astype(float)-q.target)+q.date.str[5:7].astype(float)
    assert q.loc[dt.isna(),'card'].eq(6).all()
    q['t']=dt.fillna(18).clip(0,18).astype(int)
    assert q.t.sub(12).clip(0,6).eq(q.card).all()
    assert q.imo.is_unique
    return q

def analyse(name,d,keys=('target','builder'),size=None,H=18,rotation=False):
    rng=np.random.default_rng(SEED)
    groups=[]
    simulated=np.zeros((B,2))
    curve=np.zeros((H,6))
    for k,g in d.groupby(list(keys)):
        if g.owner.nunique()<2: continue
        t=np.minimum(g.t.to_numpy(),H)
        N=len(t)
        if rotation:
            perm=t[(np.arange(N)+rng.integers(0,N,(B,1)))%N]
        else:
            perm=rng.permuted(np.broadcast_to(t,(B,N)),axis=1)
        for owner,ix in g.groupby('owner').indices.items():
            n=len(ix)
            if n<2 or (size and n!=size): continue
            u=t[ix]
            D=comb(N,n)
            K=(t[:,None]<=np.arange(H)).sum(axis=0)
            zero=np.array([comb(N-int(j),n)/D for j in K])
            full=np.array([comb(int(j),n)/D for j in K])
            z=(min(u)>np.arange(H)).astype(int)
            f=(max(u)<=np.arange(H)).astype(int)
            curve+=np.stack([z,f,1-z-f,zero,full,1-zero-full],axis=1)
            lo,hi=min(u),max(u)
            e0,e1=zero.sum(),H-full.sum()
            seq=sorted(t)
            assert abs(e1-e0-sum(x*(comb(i,n-1)-comb(N-1-i,n-1)) for i,x in enumerate(seq))/D)<1e-8
            sim=perm[:,ix]
            simulated[:,0]+=sim.min(axis=1)
            simulated[:,1]+=sim.max(axis=1)
            groups.append(dict(sample=name,target=k[0],builder=k[1],stratum=' '.join(map(str,k)),N=N,owner=owner,n=n,
                               months=' '.join(map(str,u)),members=' '.join(g.imo.iloc[ix]),
                               first=lo,last=hi,partial=hi-lo,ref_first=e0,ref_last=e1,ref_partial=e1-e0,
                               empty_diff=lo-e0,full_diff=e1-hi,contraction=e1-e0-hi+lo))
    a=pd.DataFrame(groups)
    G=len(a)
    out=dict(sample=name,ships=len(d),groups=G,members=a.n.sum(),strata=a.stratum.nunique(),owners=a.owner.nunique(),
             builders=a.builder.nunique(),shorter=(a.contraction>1e-8).sum(),longer=(a.contraction< -1e-8).sum())
    for col,draw in zip(['first','last','partial'],[simulated[:,0],simulated[:,1],simulated[:,1]-simulated[:,0]]):
        draw=draw/G
        obs,ref=a[col].mean(),a['ref_'+col].mean()
        if rotation:
            # Mean of a random rotation is obtained by integration over cyclic shifts below.
            refs=[]
            for row in a.itertuples():
                q=d[(d.target==row.target)&(d.builder==row.builder)]
                ix=np.where(q.owner==row.owner)[0]
                z=np.minimum(q.t.to_numpy(),H)
                v=z[(ix+np.arange(len(z))[:,None])%len(z)]
                refs.append({'first':v.min(1),'last':v.max(1),'partial':np.ptp(v,axis=1)}[col].mean())
            ref=np.mean(refs)
            if col=='partial':
                v=a.partial.to_numpy()-np.asarray(refs)
                out.update(shorter=sum(v < -1e-8),longer=sum(v > 1e-8))
        assert abs(draw.mean()-ref)<.09
        out.update({col:obs,'ref_'+col:ref,'p_'+col:(1+(np.abs(draw-ref)>=abs(obs-ref)-1e-9).sum())/(1+B),
                    'lo_'+col:np.quantile(draw,.025),'hi_'+col:np.quantile(draw,.975)})
    out['reduction']=out['ref_partial']-out['partial']
    if not rotation:
        assert np.isclose(curve[:,2].sum()/G,out['partial'])
        assert np.isclose(curve[:,5].sum()/G,out['ref_partial'])
        A.append(a)
        C.extend([dict(sample=name,month=j,groups=G,**dict(zip(['none','full','partial','ref_none','ref_full','ref_partial'],v))) for j,v in enumerate(curve)])
    O.append(out)

def profile(d):
    rows=[]
    for (year,builder,owner),g in d.groupby(['target','builder','owner']):
        if len(g)<2:continue
        row=dict(target=year,builder=builder,owner=owner,n=len(g),first=g.t.min(),last=g.t.max(),span=g.t.max()-g.t.min(),
                 met=g.y.min(),june=g.t.le(6).sum(),dec=g.t.le(12).sum(),jan=g.t.le(13).sum())
        rows.append(row)
    q=pd.DataFrame(rows)
    save('profile11_all',q)
    print(q.groupby('met').span.describe())
    z=q[q.met==1]
    print('by December, >=3, >=6, June any, June partial',len(z),sum(z.span>=3),sum(z.span>=6),sum(z.june>0),sum((z.june>0)&(z.june<z.n)))
    print('December discrepancy',sum(d.t.le(12)!=d.y))
    print(d.groupby('target').agg(ships=('imo','size'),dated=('date','count'),met=('y','sum')).join(q.groupby('target').agg(groups=('n','size'),members=('n','sum'),complete=('met','sum'))))

if __name__=='__main__':
    A=[];C=[];O=[]
    x=samples()
    m=prepare(x['panel'])
    h=prepare(x['earlier'])
    t=prepare(x['trade']).merge(read('owner_archive')[['imo','site']],on='imo',validate='one_to_one')
    profile(m)
    for k,z in [('panel',m),('earlier',h),('trade',t),('no_project',m[m.project==0]),('no_Samsung',m[m.builder!='Samsung']),
                ('known',m[m.date.notna()]),('first_period',m[m.target<=2022]),('late_period',m[m.target>2022])]:
        analyse(k,z)
    analyse('capacity',m,['target','builder','m3'])
    analyse('site',t,['target','builder','site'])
    analyse('pairs',m,size=2)
    analyse('annual',m,H=12)
    analyse('rotation',m,rotation=True)
    analyse('rotation_archive',t,rotation=True)
    analyse('rotation_earlier',h,rotation=True)
    q=A[0]
    rows=[]
    for var in ['builder','target','owner']:
        for val,v in q.groupby(var):
            a=q[q[var]!=val]
            rows.append(dict(variable=var,removed=val,excluded=len(v),kept=len(a),observed=a.partial.mean(),
                             expected=a.ref_partial.mean(),reduction=a.contraction.mean(),first=a.empty_diff.mean(),full=a.full_diff.mean()))
    save('profile11_omit',rows)
    save('profile11_groups',pd.concat(A))
    save('profile11_curve',C)
    save('profile11_results',O)
    print(pd.DataFrame(O).round(4).to_string(index=False))
