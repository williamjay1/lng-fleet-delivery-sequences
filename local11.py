"""Conditional comparison preserving blocks of adjacent printed positions.
Positions refer to retained entries within each builder and target year.
"""
import numpy as np
from math import comb
from profile11 import prepare,samples,save,SEED,B
import pandas as pd

def run(d,width,offset):
    rng=np.random.default_rng(SEED)
    draws=np.zeros((B,2))
    exact=np.zeros(2)
    observed=np.zeros(2)
    rows=[]
    for key,z in d.groupby(['target','builder']):
        t=z.t.to_numpy()
        N=len(z)
        blocks=(np.arange(N)+offset)//width
        perm=np.empty((B,N),int)
        for block in np.unique(blocks):
            idx=np.where(blocks==block)[0]
            perm[:,idx]=rng.permuted(np.broadcast_to(t[idx],(B,len(idx))),axis=1)
        for owner,ix in z.groupby('owner').indices.items():
            n=len(ix)
            pm=np.ones((18,1))
            mixed=False
            for block in np.unique(blocks[ix]):
                s=t[blocks==block]
                k=sum(blocks[ix]==block)
                if k<len(s):mixed=True
                K=(s[:,None]<=np.arange(18)).sum(0)
                den=comb(len(s),k)
                prob=np.array([[comb(a,j)*comb(len(s)-a,k-j)/den for j in range(k+1)] for a in K])
                pm=np.stack([np.convolve(a,b) for a,b in zip(pm,prob)])
            assert np.allclose(pm.sum(axis=1),1)
            use=n>=2 and z.owner.nunique()>1
            X=np.arange(n+1)
            co=np.stack([((X>0)&(X<n))*use,X**2/(2*n)],axis=1)
            obs=(t[ix,None]<=np.arange(18)).sum(0)
            a=co[obs].sum(0)
            e=pm.sum(0)@co
            p=np.sort(perm[:,ix],axis=1)
            draws[:,0]+=use*(p[:,-1]-p[:,0])
            draws[:,1]+=((18-p)*(2*np.arange(n)+1)).sum(1)/(2*n)
            exact+=e
            observed+=a
            rows.append((use,mixed))
    size=sum(u for u,m in rows)
    assert size==84
    norm=np.array([size,-len(d)])
    val=(exact-observed)/norm
    dev=(exact-draws)/norm
    assert np.max(abs(dev.mean(0)))<.03
    p=(1+(abs(dev)>=abs(val)-1e-8).sum(0))/(B+1)
    return dict(width=width,offset=offset,programmes_exposed=sum(u and m for u,m in rows),
                reference=exact[0]/size,contraction=val[0],p_duration=p[0],area=val[1],p_area=p[1])

if __name__=='__main__':
    d=prepare(samples()['panel'])
    # Two local widths, every possible alignment. Width 25 is a full shuffle.
    out=[run(d,w,b) for w in [2,3,25] for b in (range(w) if w<25 else [0])]
    save('local11',out)
    print(pd.DataFrame(out).to_string(index=False))
