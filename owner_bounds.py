"""Sharp marginal bounds when a later listing alone leaves the original year uncertain."""
from owner_tests import sample, read, save
from math import comb
from itertools import product
import numpy as np
def bounds(p,unknown,spec):
    low=np.zeros(6);high=low.copy();trials=1
    for _,z in p.groupby(['target','builder']):
        sizes=[];lo=[];hi=[]
        for _,g in z.groupby('owner'):
            sizes.append(len(g));lo.append(int(g.y.sum()));hi.append(int(g.y.sum()+unknown.loc[g.index].sum()))
        n=sum(sizes);pairs=sum(comb(k,2) for k in sizes)
        if not pairs:continue
        vs=[]
        for u in product(*[range(i,j+1) for i,j in zip(lo,hi)]):
            k=sum(u)
            mixed=sum(a*(b-a) for a,b in zip(u,sizes))
            neither=sum(comb(b-a,2) for a,b in zip(u,sizes))
            m0=pairs*k*(n-k)/comb(n,2);j0=pairs*comb(n-k,2)/comb(n,2)
            vs.append([mixed,neither,mixed-m0,neither-j0,neither+.5*mixed,pairs-neither-mixed])
        low+=np.min(vs,axis=0);high+=np.max(vs,axis=0);trials*=len(vs)
    return [dict(spec=spec,uncertain=int(unknown.sum()),metric=k,low=x,high=y)
            for k,x,y in zip(['mixed','neither','mixed_gap','neither_gap','one_designated','both'],low,high)]
if __name__=='__main__':
    a=sample().dropna(subset=['y']).copy()
    u=a.active.isna()&a.delivery.isna()
    assert u.sum()==46 and a[u].y.sum()==0
    out=bounds(a,u,'later_listing')
    save('owner_bounds',out)
    print(out)
