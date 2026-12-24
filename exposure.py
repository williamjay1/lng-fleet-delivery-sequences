"""Follow the fixed annual panel for six reporting months. All analyses retrospective."""
from owner_tests import read,save,calc,sample,R
from ice_check import PROJECT
from math import comb
from itertools import combinations
import numpy as np
import pandas as pd
K=['target','builder','owner']
def build():
    p=sample().dropna(subset='y').sort_values(K+['printed_page','row_on_page','imo']).copy()
    p['y']=p.y.astype(int)
    g=read('gtt').query('owner_sample==1')
    late=read('owner_late')
    other=read('other')
    e=read('ice_status')
    h=read('hanwha')
    more=read('receipt_additions').query('event=="delivery"')
    pool=set(h.imo)|set(e.imo)|set(other.imo)
    assert len(pool)==24 and pool==set(g.query("relisted_only==1 and matched!=1").imo)-set(late.query('verified_later_delivery==1').imo)-set(more.imo)
    months={}
    checks={}
    def setm(i,d,key):
        if pd.notna(d): months[i]=(str(d)[:7],key)
    for x in g.query('matched==1 and y==0').itertuples():setm(x.imo,x.gtt_month,'gtt')
    for s in ['ice','other','han']:
        for ext in ['months','cross']:
            if not (R/(s+ext+'.csv')).exists():continue
            for x in read(s+ext).itertuples():
                if pd.notna(x.date):
                    if ext=='cross':checks[x.imo]=str(x.date)[:7]
                    setm(x.imo,x.date,s+ext)
    for x in late.itertuples():setm(x.imo,x.receipt_date,'owner_late')
    for x in more.itertuples():setm(x.imo,x.date_or_period,'receipt_additions')
    setm('9904546','2025-12','I04')
    for x in e.itertuples():setm(x.imo,x.delivery_month,'ice_status')
    for x in other.itertuples():setm(x.imo,x.delivery_date,'other')
    last=dict(zip(e.imo,e.as_of))|dict(zip(h.imo,h.status_date))|dict(zip(other.imo,other.on_order_update))
    early=read('othersuccess')
    assert set(early.imo)==set(p[p.y==1].imo) and len(early)==243
    for x in early.itertuples():setm(x.imo,x.date,'othersuccess')
    p['gtt']=p.imo.map(g.query("matched==1").set_index('imo').gtt_month)
    p['project']=p.imo.isin(PROJECT).astype(int)
    assert p.project.sum()==19
    p['traced24']=p.imo.isin(pool).astype(int)
    p['later_status']=p.imo.map(last)
    p['date']=p.imo.map({k:v[0] for k,v in months.items()})
    p['basis']=p.imo.map({k:v[1] for k,v in months.items()})
    p['cross']=p.imo.map(checks)
    p['basis']=p.basis.fillna(p.imo.map({i:'other' if i in set(other.imo) else 'ice_status' if i in set(e.imo) else 'hanwha' for i in pool}))
    p['basis']=p.basis.fillna('annual')
    def length(x,f):
        if x.y==1:return 0
        date=x.date if f=='card' or pd.isna(x.gtt) else x.gtt
        if pd.isna(date):
            assert pd.notna(x.later_status) and str(x.later_status)[:7]>=str(x.target+1)+'-06',x
            return 6
        m=12*(int(date[:4])-x.target-1)+int(date[5:7])
        assert m>0,x
        return min(m,6)
    for lab in ('card','supplier'):
        p[lab]=[length(x,lab) for x in p.itertuples()]
    assert (p.y.eq(0)&p.date.notna()).sum()==49
    assert (p.date.notna().sum()==292 and (p[p.y==1].date.str[:4].astype(int)<=p[p.y==1].target).all())
    print('Calendar month disagreement',p[(p.gtt.notna())&(p.gtt!=p.date)][['imo','date','gtt']].to_string(index=False))
    save('followup',p[K+['imo','y','project','traced24','date','basis','later_status','gtt','cross','card','supplier']])
    return p
def summarise(p,label,f='card',ns=30000):
    rng=np.random.default_rng(20261224)
    summary=[];groups=[];agg=[]
    for _,v in p.groupby(K[:2]):
        d=v[f].to_numpy(dtype=int)
        n=len(d)
        if n<2:continue
        # The same within-stratum shuffle applies to every programme and every horizon.
        sh=np.vstack([d,d[rng.random((ns,n)).argsort(axis=1)]])
        for (t,b,o),z in v.groupby(K):
            ix=v.index.get_indexer(z.index);k=len(ix)
            if k<2:continue
            a=sh[:,ix]
            sort=np.sort(a,axis=1)
            lo=sort[:,0];fix=a.mean(axis=1);hi=sort[:,-1]
            pairs=np.array(list(combinations(range(k),2)))
            mins=np.minimum(a[:,pairs[:,0]],a[:,pairs[:,1]])
            val=[lo,fix,fix-lo,(k-1)*fix-(a.sum(axis=1)-hi),a.sum(axis=1)-hi,mins.sum(axis=1)]
            agg.append(np.array(val))
            groups.append(dict(subset=label,target=t,builder=b,owner=o,n=k,pairs=len(pairs),first=lo[0],listed=a[0,0],fixed=fix[0],gain=fix[0]-lo[0],q_last=val[4][0],gain_last=val[3][0],pair_sum=val[5][0],profile=' '.join(map(str,a[0]))))
    df=pd.DataFrame(groups)
    for i,name in enumerate(['first','uniform','gain','gain_last','q_last','pair_first']):
        den=len(df) if i<5 else df.pairs.sum()
        v=np.sum([a[i] for a in agg],axis=0)/den
        if i in [0,5]:
            # Exact mean of a minimum by simple random sampling without replacement.
            sums=0.
            for _,u in p.groupby(K[:2]):
                for _,z in u.groupby(K):
                    k=len(z)
                    if k<2:continue
                    m=2 if i==5 else k
                    sums+=(comb(k,2) if i==5 else 1)*sum(comb(int((u[f]>=j).sum()),m)/comb(len(u),m) for j in range(1,7))
            ref=sums/den
        elif i in (1,2):
            uniform=sum(u[f].mean()*(u.groupby(K).size()>=2).sum() for _,u in p.groupby(K[:2]))/len(df)
            ref=uniform if i==1 else uniform-summary[0]['benchmark']
        else:ref=v[1:].mean()
        summary.append(dict(subset=label,metric=name,ships=len(p),groups=len(df),pairs=df.pairs.sum(),observed=v[0],total=v[0]*den,benchmark=ref,p025=np.quantile(v[1:],.025),p975=np.quantile(v[1:],.975),two=(1+np.sum(abs(v[1:]-ref)>=abs(v[0]-ref)-1e-10))/(ns+1),replicates=ns))
    return groups,summary
def run():
    p=build()
    print('Months',p.groupby(['y','basis']).size())
    tests=[];summ=[];gr=[];rows=[]
    for label,q in [('all',p),('outside',p[p.project==0]),('no_samsung',p[p.builder!='Samsung']),('no_both',p[(p.project==0)&(p.builder!='Samsung')]),('supplier',p),('omit_status',p[(p.traced24==0)|p.date.notna()]),('no_five',p[~p.imo.isin(read('other').query('status=="on_order"').imo)])]:
        f='supplier' if label=='supplier' else 'card'
        tests.append(calc(q,label,full=True))
        gg,ss=summarise(q,label,f)
        summ+=ss;gr+=gg
        for j in range(6):
            t=q.assign(y=(q[f]<=j).astype(int))
            z=calc(t,label+'_'+str(j))
            rows.append(dict(subset=label,month=j,unavailable=len(t)-t.y.sum(),one=z['mixed'],neither=z['neither'],groups_none=sum(g['first']>j for g in gg),groups_partial=sum(g['first']<=j<max(map(int,g['profile'].split())) for g in gg),expected=z['neither_mean']))
        assert sum(a['neither'] for a in rows[-6:])==sum(a['pair_sum'] for a in gg)
        assert sum(a['groups_none'] for a in rows[-6:])==sum(a['first'] for a in gg)
    save('project_tests',tests);save('duration_groups',gr);save('duration_tests',summ);save('duration_curve',rows)
    print(pd.DataFrame(tests)[['design','ships','groups','pairs','mixed','mixed_mean','mixed_two','neither','neither_mean','neither_two']].round(4).to_string(index=False))
    print(pd.DataFrame(summ).query("metric in ['first','pair_first','gain']").round(4).to_string(index=False))
if __name__=='__main__':run()

