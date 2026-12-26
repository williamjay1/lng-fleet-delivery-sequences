"""Two commitments. Enumerate admissible vessel assignments, independent of the exchange code."""
from exercise9 import read,groups,R
from itertools import combinations,permutations
import pandas as pd
from scipy.optimize import linear_sum_assignment
import numpy as np
def save(rows,name):
    pd.DataFrame(rows).to_csv(R/('access10_'+name+'.csv'),index=False,float_format='%.12g',lineterminator='\n')
def run():
    roster=read('validation_panel')
    sizes={int(x.imo):int(x.m3) for x in roster.itertuples() if str(x.imo).isnumeric()}
    sizes2=sizes.copy()
    sizes2.update({int(x.imo):int(x.capacity_m3) for x in read('nomination8_links').itertuples()})
    early=read('customers9_groups').query("q==2 and cohort=='panel' and n>=3 and prior==1 and complete==1")
    labels=read('client_links').set_index('imo').customer.to_dict()
    check=read('capital21_clients')
    assert set(check.imo)=={9862918,9862920,9879698,9884021}
    labels.update(check.set_index('imo').customer.to_dict())
    draws=[]
    for a,ids,t in groups():
        if a.cohort!='panel':continue
        row=early[(early.owner==a.owner)&(early.target==a.target)&(early.builder==a.builder)]
        aux=set(ids)==set(check.imo)
        if not len(row) and not aux:continue
        if not aux:z=row.iloc[0]
        who=[labels[j] for j in ids]
        assert all(who)
        for version in ('issuer','register'):
            cap=[(sizes2 if version=='issuer' else sizes)[j] for j in ids]
            for rule in ['all','at_least','equal']:
                for i,j in combinations(range(a.n),2):
                    jobs=(i,j)
                    def ok(u,k):
                        return (rule=='all' or cap[k]==cap[u] or (rule=='at_least' and cap[k]>cap[u]))
                    feasible=[(x,y) for x,y in permutations(range(a.n),2) if ok(i,x) and ok(j,y)]
                    foreign=lambda x,y:int(who[x]!=who[i])+int(who[y]!=who[j])
                    base=t[i]+t[j]
                    best=[base-min(t[x]+t[y] for x,y in feasible if foreign(x,y)<=s) for s in range(3)]
                    assert 0<=best[0]<=best[1]<=best[2]
                    out=dict(issuer="Capital" if aux else z.issuer,target=a.target,builder=a.builder,source=version,rule=rule,
                        strict=0 if aux else int(z.storage+z.bareboat+z.trade_press==0),
                        pair=str(ids[i])+' '+str(ids[j]),same=best[0],one=best[1],open=best[2],
                        gain=best[2]-best[0],first=best[1]-best[0],second=best[2]-best[1])
                    for s in [0,2]:
                        D=np.array([[float(t[k]) if ok(u,k) and (s==2 or who[u]==who[k]) else np.inf
                                    for k in range(a.n)] for u in jobs])
                        val=D[linear_sum_assignment(D)].sum()
                        assert base-val==best[s]
                        col=D.argmin(axis=1);single=D.min(axis=1)
                        # If the two minima collide the cheaper fallback resolves the conflict.
                        gap=0
                        if col[0]==col[1]:gap=min(np.delete(D,col[0],axis=1).min(axis=1)-single)
                        assert val==single.sum()+gap
                        out['gap_'+str(s)]=int(gap)
                    out['separate']=out['gain']+out['gap_2']-out['gap_0']
                    out['false_positive']=int(out['gain']==0 and out['separate']>0)
                    assert out['separate']>=0
                    if rule=='all' and not aux and z.issuer=='NYK':
                        proj=[int(x==9796793) for x in ids]
                        out['same_project']=base-min(t[x]+t[y] for x,y in feasible if proj[x]==proj[i] and proj[y]==proj[j])
                    draws.append(out)
    save(draws,'draws')
    x=pd.DataFrame(draws)
    m=x.groupby(['issuer','target','builder','source','rule','strict'],as_index=False).agg(
        pairs=('pair','size'),**{k:(k,'mean') for k in ['same','one','open','gain','first','second','separate','same_project']},
        positive=('gain',lambda s:int((s>0).sum())),illusory=('false_positive','sum'))
    assert len(m)==(len(early)+1)*6
    for z in m[m.rule=='all'].itertuples():
        if z.issuer=="Capital" and z.target==2021:continue
        base=early[(early.issuer==z.issuer)&(early.builder==z.builder)&(early.target==z.target)].iloc[0]
        assert np.isclose(z.gain,base.gain) and np.isclose(z.separate,base.apparent)
    save(m,'summary')
    strict=m[m.strict.eq(1)]
    for src in ['issuer','register']:
        for rule in ['all','at_least','equal']:
            q=strict[(strict.source==src)&(strict.rule==rule)]
            print('Conventional service',src,rule,'all / outside GasLog',q.gain.mean(),q[q.issuer!='GasLog'].gain.mean())
    print('Verified two job matchings and fallback identities',len(x))
if __name__=='__main__':run()
