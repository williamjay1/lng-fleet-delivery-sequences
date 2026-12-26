"""One source conflict in the late customer sample. Change only dated owner entries."""
import pandas as pd
import numpy as np
from itertools import combinations
from exercise9 import read,groups,R,gains
def run():
    # Knutsen Group investor presentation, e9K, PDF p. 77 rows 29,32,33,34.
    dates={'8180':'2025-06-09','3380':'2025-06-26','3381':'2025-06-30','3382':'2025-08-31'}
    x=read('client_links').set_index('imo')
    g=read('followup').set_index('imo')
    main=read('exercise9_groups').query("cohort=='panel' and n>=3 and q==2 and scheme=='pool' and cost==0")
    assert len(main)==37
    for a,ids,t in groups():
        if a.cohort=='panel' and 9975507 in ids:break
    else:raise ValueError('Missing programme')
    hl=[str(x.loc[i,'hull']) for i in ids]
    assert set(hl)==set(dates)|{'3383','3384','8181'}
    labs=x.loc[ids,'customer'].tolist()
    results=[]
    for src in ['register','supplier','owner_dated','delivery_news']:
        m=[g.loc[i,'date'] for i in ids]
        if src=='supplier':m=[g.loc[i,'gtt'] for i in ids]
        if src=='owner_dated':m=[dates.get(h,y)[:7] for h,y in zip(hl,m)]
        if src=='delivery_news':
            news={'3380':'2025-06','3381':'2025-07'}
            m=[news.get(h,y) for h,y in zip(hl,m)]
        days=np.array([pd.Period(z,freq='M').ordinal for z in m])
        seq=[]
        for pair in combinations(range(a.n),2):
            pooled,ps=gains(days,['all']*len(ids),pair)
            restricted,rs=gains(days,labs,pair)
            gain=sum(pooled)-sum(restricted)
            apparent=sum(ps)-sum(rs)
            seq.append([sum(pooled),sum(ps),gain,apparent,int(gain>0 and apparent==0)])
        vals=pd.DataFrame(seq,columns=['joint','standalone','gain','apparent','missed'])
        results.append(dict(source=src,**{'h'+h:z for h,z in zip(hl,m)},**vals.drop(columns='missed').mean().to_dict(),
            missed=vals.missed.sum(),joint_37=main.joint.mean()+(vals.joint.mean()-seqbase if results else 0)/37,
            separate_37=main.standalone.mean()+(vals.standalone.mean()-sepbase if results else 0)/37))
        if len(results)==1:seqbase=vals.joint.mean();sepbase=vals.standalone.mean()
    assert [z['missed'] for z in results]==[10,0,0,10]
    pd.DataFrame(results).to_csv(R/'date_conflict.csv',index=False,float_format='%.12g',lineterminator='\n')
if __name__=='__main__':run()
