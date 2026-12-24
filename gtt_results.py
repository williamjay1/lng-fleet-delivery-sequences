"""External date checks, count scoring and coverage of the relisted cases."""
from owner_tests import sample, read, save, calc
from owner_bounds import bounds
import numpy as np
import pandas as pd
p=sample().dropna(subset='y')
a=read('gtt').query("cohort=='panel' and owner_sample==1").set_index('imo')
assert len(a)==len(p)==314 and set(a.index)==set(p.imo)
g=p.join(a[['matched','gtt_month','gtt_y','relisted_only']],on='imo')
keys=['target','builder','owner']
g['complete']=g.groupby(keys).matched.transform('min')
g['n']=g.groupby(keys).y.transform('size')
q=g[g.matched==1].copy()
print(pd.crosstab(g.y,g.matched));print(q[q.gtt_y==0].gtt_month.str[-2:].value_counts())
assert (q.gtt_y==q.y).all()
out=[calc(q.assign(y=q.gtt_y),'matched_month',full=True)]
d=read('owner_late')
direct=set(d[d.verified_later_delivery==1].imo)|set(read('receipt_additions').query("event=='delivery'").imo)
strict=direct|set(q[q.relisted_only==1].imo)
print('direct',len(direct),'augmented',len(strict))
u=g.relisted_only.eq(1)&~g.imo.isin(strict)
out.append(calc(g[~u],'later_month',full=True))
lim=bounds(g,u,'later_month')
for name,inc in [('standard_size',g.m3!=172600),('yr2025',g.target==2025)]:
    lim.extend(bounds(g[inc],u[inc],name))
    out.append(calc(g[inc&~u],name,full=True))
save('gtt_bounds',lim)
save('gtt_tests',out)
print(pd.DataFrame(out)[['design','ships','pairs','mixed','mixed_mean','mixed_two','neither','neither_mean','neither_two']].round(5).to_string(index=False))
print(pd.DataFrame(lim).query("metric in ['neither','neither_gap','mixed','mixed_gap']").round(5).to_string(index=False))
pred=read('owner_predictions').query("spec=='rolling'")
z=g.query('target>=2023 and n>=2').groupby(keys).agg(total=('y','size'),gtt_count=('gtt_y','sum'),matched=('matched','sum'),by=('y','sum')).reset_index().rename(columns={'target':'year'})
s=pred.merge(z,validate='many_to_one')
assert len(s)==210 and (s['by']==s.k).all()
scores=[]
for label,sel in [('complete',s.matched==s.total),('incomplete',s.matched!=s.total)]:
    for m,t in s[sel].groupby('model'):
        scores.append(dict(coverage=label,model=m,groups=len(t),ships=t.n.sum(),matched=t.matched.sum(),arrivals=t.k.sum(),zero=(t.k==0).sum(),full=(t.k==t.n).sum(),predicted_zero=t.none.sum(),rps=t.rps.mean()))
save('gtt_scores',scores)
print(pd.DataFrame(scores).round(5).to_string(index=False))
# How long do the observed gaps last in the monthly subset?
q['months']=(q.gtt_month.str[:4].astype(int)-q.target-1)*12+q.gtt_month.str[-2:].astype(int)
q['months']=q.months.clip(lower=0)
assert ((q.months==0)==(q.y==1)).all()
horizon=[]
for h in range(13):
    row=calc(q.assign(y=(q.months<=h).astype(int)),'month_'+str(h),full=True)
    horizon.append(row)
save('horizon',horizon)
print(pd.DataFrame(horizon)[['design','success','mixed','neither','neither_mean','neither_two']].round(4).to_string(index=False))
from itertools import product
from math import comb
# All assignments in the 2025 stratum. Exact reference re-estimated on each completion.
t=g[g.target==2025].copy()
ids=t.loc[u[t.index],'imo'].tolist()
risk=[]
for x in product((0,1),repeat=len(ids)):
    y=t.copy()
    y.loc[y.imo.isin(ids),'y']=x
    rr=calc(y,'s'+''.join(map(str,x)),full=True)
    rr['ids_in_bit_order']=' '.join(ids)
    risk.append(rr)
save('completions_2025',risk)
print(pd.DataFrame(risk)[['neither_two','mixed_two','neither','neither_mean']].agg(['min','max']))
print('effective',pd.DataFrame(risk).neither_two.lt(.05).sum())
print(q.groupby(keys).months.agg(['size','sum','min','max']).query('size>1 and sum>0').to_string())

# Paired bounds for frozen forecast differences. Keep training unchanged.
z=g.query('target>=2023 and n>=2').copy()
z['open_test']=u[z.index].astype(int)
missing=z.groupby(keys).open_test.sum().to_dict()
diff=[]
for (t,b,owner),group in pred.groupby(['year','builder','owner']):
    pm={r.model:np.fromstring(r.pmf,sep=' ') for r in group.itertuples()}
    k=int(group.k.iloc[0]); n=int(group.n.iloc[0]);m=missing[t,b,owner]
    outcome=np.arange(n)[None,:]>=np.arange(k,k+m+1)[:,None]
    R={j:((np.cumsum(a)[:-1][None,:]-outcome)**2).mean(axis=1) for j,a in pm.items()}
    for j in R:
        assert abs(R[j][0]-group[group.model==j].rps.iloc[0])<1e-8
        delta=R[j]-R['Independent']
        diff.append(dict(target=t,builder=b,owner=owner,n=n,k=k,open=m,model=j,zero_low=int(k+m==0),zero_high=int(k==0),base=delta[0],low=delta.min(),high=delta.max(),score_lo=R[j].min(),score_hi=R[j].max()))
save('score_bounds_groups',diff)
res=pd.DataFrame(diff)
summary=res.groupby('model').agg(groups=('n','size'),affected=('open',lambda x:int((x>0).sum())),observed=('k','sum'),open=('open','sum'),zero_low=('zero_low','sum'),zero_high=('zero_high','sum'),delta=('base','mean'),delta_low=('low','mean'),delta_high=('high','mean'),rps_low=('score_lo','mean'),rps_high=('score_hi','mean')).reset_index()
print(summary.round(7).to_string(index=False))
save('score_bounds',summary)

# Independent check of restricted waiting times from the pair list.
from itertools import combinations
wait=[]
for key,cell in q.groupby(keys):
    for (i,x),(j,y) in combinations(zip(cell.imo,cell.months),2):
        wait.append(dict(target=key[0],builder=key[1],owner=key[2],vessel_i=i,vessel_j=j,count_duration=min(x,y)))
assert len(wait)==152
v=[row['count_duration'] for row in wait if row['count_duration']>0]
assert sum(v)==sum(h['neither'] for h in horizon)==40
assert sorted(v)==[2,2,2,4,4,5,5,6,10]
save('waiting_pairs',wait)
