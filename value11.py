"""Observed and conditional reference distributions of delivered shares.
All groups are included, even single ships. Each delivered ship has mass one.
"""
from profile11 import prepare,samples,read,save,B,SEED
from math import comb
import pandas as pd
import numpy as np

def study(label,d,keys=['target','builder'],rotation=False):
    rng=np.random.default_rng(SEED)
    bysize=d.groupby(keys+['owner']).size()
    L=max(bysize)
    q=np.array(sorted({k/n for n in bysize for k in range(1,n)}))
    m=len(q)
    S=len(d)
    cut=np.arange(1,L)
    F=np.zeros((18,m+L-1))
    E=F.copy()
    draws=np.zeros((B,m+L-1))
    block=[]
    for key,z in d.groupby(keys):
        t=z.t.to_numpy()
        N=len(z)
        K=(t[:,None]<=np.arange(18)).sum(0)
        if rotation:
            perm=t[(np.arange(N)+rng.integers(0,N,(B,1)))%N]
            roll=t[(np.arange(N)+np.arange(N)[:,None])%N]
        else:
            perm=rng.permuted(np.broadcast_to(t,(B,N)),axis=1)
        v=np.zeros(m)
        for owner,ix in z.groupby('owner').indices.items():
            n=len(ix)
            cap=np.r_[n*q,cut]
            step=np.minimum(np.arange(n+1)[:,None],cap)
            diff=np.diff(step,axis=0)
            a=(t[ix,None]<=np.arange(18)).sum(0)
            if rotation:
                cnt=(roll[:,ix,None]<=np.arange(18)).sum(1)
                ref=step[cnt].mean(0)
            else:
                pmf=np.array([[comb(k,j)*comb(N-k,n-j)/comb(N,n) for j in range(n+1)] for k in K])
                ref=pmf@step
            F+=step[a]
            E+=ref
            v+=(ref-step[a]).sum(0)[:m]
            # Each jth rank contributes for H minus its truncated delivery time.
            assert np.allclose((18-np.sort(t[ix]))@diff,step[a].sum(0))
            draws+=(18-np.sort(perm[:,ix],axis=1))@diff
        block.append([key[0],key[1],N,*v])
    ref=E.sum(0)
    obs=F.sum(0)
    delta=ref-obs
    stats=ref-draws
    assert np.max(abs(stats.mean(axis=0)))/S<.01
    # Finite breakpoints suffice. Raw pooled totals used for each test.
    tests=[]
    for j,c in enumerate(np.r_[q,cut]):
        tp='share' if j<m else 'count'
        nrm=S if j<m else len(bysize)
        tests.append(dict(sample=label,scale=tp,cap=c,total_groups=len(bysize),ships=S,
                  observed=obs[j]/nrm,expected=ref[j]/nrm,gap=delta[j]/nrm,total_gap=delta[j],
                  p=(1+(abs(stats[:,j])>=abs(delta[j])-1e-8).sum())/(1+B)))
    # Directional global summary and two sided diagnostic on the area under the curve.
    def area(x):
        return x@(np.diff(np.r_[0,q,1])[:-1]+np.diff(np.r_[0,q,1])[1:])*.5/S
    sim=area(stats[:,:m])
    a=area(delta[:m])
    months=(E-F)[:,:m]/S
    pos=months.min(1)>1.e-9
    print(label,'ships',S,'groups',len(bysize),'knots',m,'positive',sum(delta[:m]>1e-8),
          'area',a,'months positive',np.where(pos)[0])
    OUT.extend(tests)
    SUM.append(dict(sample=label,ships=S,groups=len(bysize),knots=m,positive=sum(delta[:m]>1e-8),
            min_gap=delta[:m].min()/S,area=a,area_p=(1+sum(abs(sim)>=abs(a)-1.e-10))/(B+1),
            share_half=delta[np.argmin(abs(q-.5))]/S,above_months=pos.sum(),
            same_sign_draws=sum((stats[:,:m].min(1)>1e-8)),lower=np.quantile(sim,.025),upper=np.quantile(sim,.975)))
    if label=='panel':
        for j,c in enumerate(q):
            for i in range(18):
                MONTH.append(dict(month=i,cap=c,gap=months[i,j]))
        # Keep the original cap grid on deletion of a builder or year.
        y=pd.DataFrame(block,columns=['target','builder','n',*q])
        for col in ['target','builder']:
            for name in sorted(y[col].unique()):
                z=y[y[col]!=name]
                u=z[q].sum(axis=0).to_numpy()/z.n.sum()
                OMIT.append(dict(variable=col,deleted=name,ships=z.n.sum(),minimum=min(u),maximum=max(u),
                            positive=sum(u>1e-8),area=area(u*S)))
        # Algebraic check, equal average delivered fraction across allocations.
        tot=(d.t.values[:,None]<=np.arange(18)).sum(0)
        assert np.allclose(tot,[sum((d.t<=i)) for i in range(18)])
        area2=0
        for key,z in d.groupby(keys):
            N=len(z)
            p=(z.t.values[:,None]<=np.arange(18)).mean(0)
            for owner,g in z.groupby('owner'):
                n=len(g)
                x=(g.t.values[:,None]<=np.arange(18)).mean(0)
                second=p**2+p*(1-p)*(N-n)/max(N-1,1)/n
                area2+=n*(x**2-second).sum()/2/S
        assert np.isclose(area2,a)
if __name__=='__main__':
    OUT=[];SUM=[];MONTH=[];OMIT=[]
    x=samples()
    d=prepare(x['panel'])
    for name,q in [('panel',d),('earlier',prepare(x['earlier'])),('trade',prepare(x['trade'])),
                   ('known',d[d.date.notna()]),('no_Samsung',d[d.builder!='Samsung']),
                   ('no_project',d[d.project==0]),('first_period',d[d.target<=2022]),('late_period',d[d.target>2022])]:
        study(name,q)
    study('capacity',d,['target','builder','m3'])
    study('rotation',d,rotation=True)
    matching=d.groupby(['target','builder','owner']).imo.transform('size')
    study('equal_size',d.assign(order_n=matching),['target','builder','order_n'])
    g=read('validation11_dates').set_index('imo').gtt
    dt=d.imo.map(g).fillna(d.date)
    s=12*(dt.str[:4].astype(float)-d.target)+dt.str[5:7].astype(float)
    study('supplier',d.assign(t=s.fillna(18).clip(0,18).astype(int)))
    study('year_only',d.assign(t=d.t.clip(upper=12)))
    save('value11_curve',OUT)
    save('value11_results',SUM)
    save('value11_month',MONTH)
    save('value11_omit',OMIT)
