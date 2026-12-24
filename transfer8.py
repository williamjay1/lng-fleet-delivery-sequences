"""Paired source substitution and fixed forecast diagnostics. Run after robust8.py."""
from owner_tests import read,save
from robust8 import KEY
import numpy as np
import pandas as pd

def run():
    x=read('followup')
    g=read('robust8_groups').query("metric=='calendar' and cohort=='panel'").copy()
    a=x.set_index('imo')
    out=[]
    for _,q in g.iterrows():
        z=a.loc[q.print_ids.split()]
        if z.gtt.isna().any(): continue
        assert len(z)==q.n
        for src in ['date','gtt']:
            ix=12*z[src].str[:4].astype(int).to_numpy()+z[src].str[5:7].astype(int).to_numpy()
            v=ix-ix.min()
            out.append(dict(target=q.target,owner=q.owner,builder=q.builder,n=q.n,numbered=q.numbered,
                          source=src,first=int(v[0]),uniform=v.mean(),imo=int(v[int(q.low_imo_slot)-1]),
                          varying=int(max(v)>0),earliest=int(v[0]==0 and max(v)>0),
                          any_change=int(z.gtt.ne(z.date).any())))
    save('transfer8_source',out)
    t=pd.DataFrame(out)
    print(t.groupby(['source','numbered']).agg({'n':['size','sum'],'first':'mean','uniform':'mean','imo':'mean','varying':'sum','earliest':'sum','any_change':'sum'}).round(4).to_string())
    print(t.groupby('source').agg({'n':['size','sum'],'first':'mean','uniform':'mean','imo':'mean','varying':'sum','earliest':'sum','any_change':'sum'}).round(4).to_string())
    m=read('owner_predictions').query("spec=='rolling'").rename(columns={'year':'target'}).copy()
    x["early"]=x.date.fillna("9999").str[:4].astype(int).lt(x.target)
    known=x.groupby(KEY).agg(n0=('imo','size'),k0=('y','sum'),arctic=('project','max'),early=('early','max')).reset_index()
    m=m.merge(known,on=KEY,validate='many_to_one')
    assert len(m)==42*5 and (m.n0==m.n).all() and (m.k0==m.k).all()
    results=[]
    for name,q in [('rolling',m),('omit_early_groups',m[~m.early]),('omit_project',m[m.arctic==0]),('omit_samsung',m[m.builder!='Samsung']),
                  ('omit_both',m[(m.arctic==0)&m.builder.ne('Samsung')])]:
        for model,z in q.groupby('model'):
            results.append(dict(sample=name,model=model,groups=len(z),ships=z.n.sum(),observed=z.k.sum(),predicted=z['mean'].sum(),
                  zero=z.k.eq(0).sum(),pzero=z.none.sum(),rps=z.rps.mean(),brier=z.brier0.mean()))
    h=read('history_predictions')
    for (name,model),z in h.groupby(['source','model']):
        results.append(dict(sample=name,model=model,groups=len(z),ships=z.n.sum(),observed=z.k.sum(),predicted=z.mu.sum(),
                  zero=z.k.eq(0).sum(),pzero=z.expected0.sum(),rps=z.rps.mean(),brier=z.brier0.mean()))
    save('transfer8_forecasts',results)
    print(pd.DataFrame(results).round(4).to_string(index=False))
if __name__=='__main__':run()
