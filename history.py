"""Vessel disjoint backward tests. No tuning on the earlier vessels."""
from owner_tests import read,save,calc,sample,R
from owner_predict import fit_rho,pmf,BLOC
from exposure import summarise,K
import numpy as np
import pandas as pd
def build():
    h=read('history_all')
    from panel import norm
    z=pd.concat([h.query('edition==2015 and target==2016'),read('ice16').assign(edition=2016,target=2017)],ignore_index=True)
    z['builder']=z.yard.map(lambda x:norm(x.replace('Kawaski','Kawasaki')))
    z['repeat']=z.imo.duplicated()
    assert z.imo.str.fullmatch('[0-9]{7}').all()
    assert all(sum(int(c)*(7-k) for k,c in enumerate(i[:6]))%10==int(i[-1]) for i in z.imo)
    a=read('owner_archive').dropna(subset=['owner','y']).copy()
    a['card_date']=a.imo.map(read('archive_links').dropna(subset='imo').set_index('imo').card_date)
    a['date']=a.card_date.map(lambda v:'20'+v.split('.')[2]+'-'+v.split('.')[1])
    a['basis']='archive_links'
    a['source']='Trade'
    a['owner']=a.owner.str.lower()
    dates={}
    for s in ('icehist','otherhist','hanhist','iceextra'):
        if (R/(s+'.csv')).exists():
            for x in read(s).itertuples():
                if pd.notna(x.date):dates[x.imo]=(str(x.date)[:7],s)
    z['date']=z.imo.map({k:x[0] for k,x in dates.items()})
    z['basis']=z.imo.map({k:x[1] for k,x in dates.items()})
    z['owner']=z.label.str.strip().str.lower()
    z['status']='use'
    for tag,flag in [('repeat',z.repeat),('size',z.m3<145000),('panel',z.imo.isin(read('validation_panel').imo)),('older',z.imo.isin(read('archive_links').imo)),('plans',z.imo.isin(read('vintage').imo)|z.imo.isin(read('forward_results').imo)),('owner missing',z.owner.isna()),('date missing',z.date.isna())]:
        z.loc[(z.status=='use')&flag,'status']=tag
    save('history_flow',z)
    print(z.status.value_counts().to_dict())
    z=z[z.status=='use'].copy()
    z['source']='IGU'
    z['y']=(z.date.str[:4].astype(int)<=z.target).astype(int)
    print('Dates',len(z),z.target.value_counts().to_dict())
    p=pd.concat([u[['source','target','builder','owner','imo','date','basis','y']] for u in [z,a]],ignore_index=True)
    p['y']=p.y.astype(int)
    p['card']=(12*(p.date.str[:4].astype(int)-p.target-1)+p.date.str[5:7].astype(int)).clip(0,6)
    assert p.imo.is_unique and not set(p.imo)&set(read('validation_panel').imo)
    assert (p.y.eq(1)==p.card.eq(0)).all()
    save('historical',p)
    return p
def run():
    p=build()
    base=sample().dropna(subset='y').sort_values(['target','builder','imo'])
    base=base[base.target<=2023].copy()
    out=[];tests=[];summary=[];groups=[]
    for typ,v in p.groupby('source'):
        tests.append(calc(v,typ,full=True))
        gg,ss=summarise(v,typ)
        summary.extend(ss);groups.extend(gg)
        for (t,b,o),z in v.groupby(K):
            n=len(z)
            if n<2:continue
            tr=base[base.builder.map(BLOC)!=BLOC.get(b,b)].copy()
            assert not set(tr.imo)&set(z.imo)
            mu,rb=fit_rho(tr)
            _,ro=fit_rho(tr.assign(builder=tr.builder+'|'+tr.owner))
            k=int(z.y.sum())
            for m,rho in [('Independent',0.),('Builder',rb),('Owner',ro)]:
                pr=pmf(n,mu,rho)
                out.append(dict(source=typ,model=m,year=t,builder=b,owner=o,n=n,k=k,rho=rho,p=mu,training=len(tr),mu=n*mu,zero=int(k==0),expected0=pr[0],rps=np.mean((np.cumsum(pr)[:-1]-(np.arange(n)>=k))**2),brier0=(pr[0]-int(k==0))**2,pmf=' '.join('%.11g'%x for x in pr)))
    save('history_tests',tests);save('history_predictions',out);save('history_duration',summary);save('history_groups',groups)
    print(pd.DataFrame(tests)[['design','ships','groups','pairs','mixed','mixed_mean','mixed_two','neither','neither_mean','neither_two']].round(5).to_string(index=False))
    print(pd.DataFrame(summary).query("metric in ['first','gain','pair_first']").round(5).to_string(index=False))
    print(pd.DataFrame(out).groupby(['source','model']).agg({'n':'sum','k':'sum','mu':'sum','zero':'sum','expected0':'sum','rps':'mean','brier0':'mean'}).round(5))
if __name__=='__main__':run()

