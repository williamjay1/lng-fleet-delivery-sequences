"""Alternative clocks, composition and influence. Analytic permutation means."""
from exposure import *
def compare(p,tag,keys=('target','builder')):
    q=p.copy()
    q['size']=q.groupby(K).imo.transform('size')
    raw=[];ref=[]
    for _,v in q.groupby(list(keys)):
        for _,u in v.groupby(K):
            k=len(u)
            if k<2:continue
            val=float(u.card.min())
            avg=u.card.mean()
            m=sum(comb(int((v.card>=i).sum()),k)/comb(len(v),k) for i in range(1,7))
            raw.append([val,avg-val,u.card.iloc[0]-val,int(avg>val),int(val>0)])
            ref.append([m,v.card.mean()-m])
    a=np.array(raw);b=np.array(ref)
    return dict(test=tag,ships=len(q),groups=len(a),first=a[:,0].mean(),first_ref=b[:,0].mean(),gain=a[:,1].mean(),gain_ref=b[:,1].mean(),
      listed_gain=a[:,2].mean(),unequal=int(a[:,3].sum()),none=int(a[:,4].sum()))
def run():
    p=read('followup')
    p['y']=p.y.astype(int)
    a=read('historical').query('source=="IGU"')
    x=read('forward_results')
    out=[]
    for n,z in [('main',p),('outside',p[p.project==0]),('no_both',p[(p.project==0)&p.builder.ne('Samsung')]),('remove_early',p[p.date.fillna('9999').str[:4].astype(int)>=p.target]),('exclude_five',p[~p.imo.isin(read('other').query('status=="on_order"').imo)]),('earlier',a),('historical_trade',read('historical').query('source=="Trade"'))]:
        out.append(compare(z,n))
    out.append(compare(p,'preserve_size',('target','builder','size')))
    d=p.copy();d.loc[d.imo=='9918028','owner']='sovcomflot'
    out.append(compare(d,'recode_mol'))
    d=p.copy();d.loc[d.imo=='9768394','card']=1
    out.append(compare(d,'charter_boris'))
    d=p.copy();d.loc[d.imo=='9896452','card']=3
    out.append(compare(d,'march_seri'))
    for i,mm in enumerate([{'9737187':0},{'9768370':1},{'9761839':4},{'9737187':0,'9768370':1,'9761839':4}]):
        d=a.copy()
        for ship,v in mm.items():d.loc[d.imo==ship,'card']=v
        out.append(compare(d,'alternative_'+str(i)))
    d=a[~a.imo.isin(['9713105','9762962','9778313','9785500','9724946'])]
    out.append(compare(d,'omit_five_units'))
    if (R/'otheropen.csv').is_file():
        dates=read('otheropen').dropna(subset='date').set_index('imo').date
        extra=sample().query("y!=y").copy()
        extra['date']=extra.imo.map(dates)
        extra=extra.dropna(subset='date')
        extra['card']=(12*(extra.date.str[:4].astype(int)-extra.target-1)+extra.date.str[5:7].astype(int)).clip(0,6)
        out.append(compare(pd.concat([p,extra],ignore_index=True),'add_outcomes'))
    back=read('history_flow').query("status in ['use','panel']").copy()
    back['date']=back.date.fillna(back.imo.map(p.set_index('imo').date))
    back['card']=(12*(back.date.str[:4].astype(int)-back.target-1)+back.date.str[5:7].astype(int)).clip(0,6)
    assert len(back)==56 and back[back.status=='panel'].card.min()>0
    out.append(compare(back,'earlier_overlap'))
    save('sensitivity',out)
    print(pd.DataFrame(out).round(4).to_string(index=False))
    influence=[]
    for n,z in [('main',p),('earlier',a)]:
        for i,k in enumerate(['builder','owner','target']):
            for label in sorted(z[k].unique()):
                influence.append(dict(sample=n,field=k,**compare(z[z[k]!=label],str(label))))
    save('influence',influence)
    v=pd.DataFrame(influence);v['change']=v.gain-v.gain_ref
    print(v.groupby(['sample','field']).change.agg(['min','max']))
if __name__=='__main__':run()
