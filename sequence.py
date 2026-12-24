"""Order known from a published list. Exact within-group ranks, conditional on observed waits."""
from owner_tests import read,save,convolve,tails
from collections import Counter
import pandas as pd
def rank(z):
    unit=[];rows=[]
    for name,p in z:
        law={0:1}
        for (t,b,o),g in p.groupby(['target','builder','owner']):
            if len(g)<2:continue
            u=g.card.to_numpy(int)
            lo=min(u)
            v=u-lo
            low=g.sort_values('imo').card.iloc[0]-lo
            unit.append(dict(sample=name,target=t,builder=b,owner=o,ships=len(g),first=g.imo.iloc[0],last=g.imo.iloc[-1],eligible=int(max(v)>0),tied_min=int((v==0).sum()),first_gap=v[0],last_gap=v[-1],low_imo_gap=low,uniform_gap=v.mean(),minimum=lo))
            law=convolve(law,Counter(map(int,v)))
        s=pd.DataFrame([i for i in unit if i['sample']==name]);x=int(s.first_gap.sum())
        r=tails(law,x)
        assert abs(r['mean']-s.uniform_gap.sum())<1.e-7
        rows.append(dict(sample=name,ships=len(p),groups=len(s),varies=s.eligible.sum(),first_best=((s.first_gap==0)&(s.eligible==1)).sum(),sum_first=x,first=s.first_gap.mean(),uniform=s.uniform_gap.mean(),last=s.last_gap.mean(),low_imo=s.low_imo_gap.mean(),mean_total=r['mean'],two=r['two'],lower=r['lower'],p025=r['lo'],p975=r['hi']))
    save('sequence_groups',unit);save('sequence_tests',rows)
    print(pd.DataFrame(rows).round(6).to_string(index=False))
if __name__=='__main__':
    m=read('followup').merge(read('owners')[['imo','printed_page','row_on_page']],on='imo',validate='one_to_one').sort_values(['printed_page','row_on_page'])
    a=read('historical')
    h=a.query("source=='IGU'").merge(read('history_flow').query("status=='use'")[['imo','page','row']],on='imo',validate='one_to_one').sort_values(['page','row'])
    t=a.query("source=='Trade'").merge(read('owner_archive').reset_index()[['imo','index']],on='imo',validate='one_to_one').sort_values('index')
    assert len(m)==314 and len(t)==36 and len(h)==49
    extra=[]
    for label,q in [('all_dates',m),('earlier_dates',h),('trade_dates',t)]:
        q=q[q.groupby(['target','builder','owner']).date.transform('count')==q.groupby(['target','builder','owner']).imo.transform('size')].copy()
        q['card']=12*(q.date.str[:4].astype(int)-q.target)+q.date.str[5:7].astype(int)
        extra.append((label,q))
    rank([('panel',m),('earlier',h),('trade',t),('both_out',m[(m.project==0)&m.builder.ne('Samsung')]),('no_early',m[m.date.fillna('9999').str[:4].astype(int)>=m.target]),('supplier',m.assign(card=m.supplier))]+extra)
