"""Rolling evaluation of actual multi-ship counts. Run from this directory."""
from owner_tests import sample, read, save
from scipy.special import betaln
from scipy.optimize import minimize_scalar
from scipy.stats import binom,betabinom
from itertools import product
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
SEED=20261215
def fit(tr,te,cols=('m3','common','load'),extra=False,omit_builder=False):
    """No label in the test set is read. Unknown builders receive a vector of zeroes."""
    out=te.copy()
    p=tr.y.mean()
    s=tr.groupby('builder').y.agg(['size','sum'])
    out['Pool']=p
    out['Builder']=te.builder.map((s['sum']+8*p)/(s['size']+8)).fillna(p)
    scaler=StandardScaler().fit(tr[list(cols)])
    encoder=OneHotEncoder(handle_unknown='ignore',sparse_output=False).fit(tr[['builder']])
    def feat(a):
        u=scaler.transform(a[list(cols)])
        return u if omit_builder else np.column_stack([u,encoder.transform(a[['builder']])])
    x=feat(tr);xt=feat(te)
    coeff=[]
    for c,lab in [(1,'Logit')]+([(.1,'Logit01'),(10,'Logit10')] if extra else []):
        m=LogisticRegression(C=c,solver='lbfgs',max_iter=2000,tol=1e-9).fit(x,tr.y)
        out[lab]=m.predict_proba(xt)[:,1]
        if c==1:
            for term,v in zip(['Intercept',*cols,*encoder.categories_[0]],[m.intercept_[0],*m.coef_[0]]):
                coeff.append(dict(year=te.target.iloc[0],term=term,coefficient=v))
    for leaf,lab,seed in [(5,'Forest',SEED)]+([(3,'Forest3',SEED),(10,'Forest10',SEED),(5,'ForestAlt',712)] if extra else []):
        tree=RandomForestClassifier(n_estimators=500,min_samples_leaf=leaf,max_features='sqrt',random_state=seed,n_jobs=1).fit(x,tr.y)
        out[lab]=tree.predict_proba(xt)[:,1]
    out['n_fit']=len(tr)
    return out,coeff
def cells(tr):
    tg=tr.groupby(['target','builder']).y.agg(['size','sum'])
    return {i:(int(g['size']),int(g['sum'])) for i,g in tg.iterrows()}
def fit_rho(tr):
    p=tr.y.mean()
    n,k=np.array(list(cells(tr).values())).T
    def objective(r):
        if r==0:return -np.sum(k*np.log(p)+(n-k)*np.log(1-p))
        d=(1-r)/r
        return -np.sum(betaln(p*d+k,(1-p)*d+n-k)-betaln(p*d,(1-p)*d))
    x=minimize_scalar(objective,bounds=(1e-6,.99999),method='bounded',options={'xatol':1e-9}).x
    if objective(x)>=objective(0):x=0.
    return p,x
def pmf(n,p,r):
    j=np.arange(n+1)
    if r==0:return binom.pmf(j,n,p)
    d=(1-r)/r
    return betabinom.pmf(j,n,p*d,(1-p)*d)
BLOC = {'Hyundai':'Hyundai', 'Hanwha':'Hanwha', 'Jiangnan':'China',
        'Dalian':'China', 'Hudong':'China', 'Samsung':'Samsung',
        'Japan Marine':'Japan Marine', 'Kawasaki':'Kawasaki',
        'Mitsubishi':'Mitsubishi', 'Zvezda':'Zvezda'}
YARDS = {'Hyundai Samho Heavy Industries':'Hyundai',
         'HD Hyundai Heavy Industries':'Hyundai',
         'Hanwha Ocean':'Hanwha', 'Jiangnan':'Jiangnan'}


def joint(x):
    p=[1.]
    for a in x:p=np.convolve(p,[1-a,a])
    return p
def run():
    base=sample().dropna(subset=['y']).sort_values(['target','builder','imo']).copy()
    base['y']=base.y.astype(int)
    te=base[(base.target>=2023)&(base.groupby(['target','builder','owner']).y.transform('size')>=2)].copy()
    assert len(te)==134
    f=read('forward_results')
    assert not set(f.imo)&set(read('owners').imo) and f.imo.nunique()==16
    f['builder']=f.yard.map(YARDS); f['target']=2026; f['owner']=f.issuer.str.lower()
    assert f.builder.notna().all()
    f['y']=f.annual_outcome
    pending=f[f.y.isna()].imo.tolist()
    assert len(pending)==2
    folds=[];out=[]
    for spec,test in [('rolling',te),('no_owner',te),('external',f)]:
        for (t,b),z in test.groupby(['target','builder']):
            tr=base[(base.target<=t-2)&(base.evidence_edition<t)&(base.builder.map(BLOC)!=BLOC[b])].copy()
            if spec=='no_owner':tr=tr[~tr.owner.isin(z.owner)]
            if spec=='external':tr=tr[tr.target<=2023]
            assert not set(tr.imo)&set(z.imo) and BLOC[b] not in tr.builder.map(BLOC).values
            p,rb=fit_rho(tr)
            _,ro=fit_rho(tr.assign(builder=tr.builder+'|'+tr.owner))
            folds.append(dict(spec=spec,year=t,held=b,bloc=BLOC[b],train=len(tr),end=tr.evidence_edition.max(),test=len(z),
                 p=p,r_builder=rb,r_owner=ro,training_IDs=' '.join(tr.imo),evaluation_IDs=' '.join(z.imo)))
            if t!=2026:z=fit(tr,z,omit_builder=True)[0]
            for owner,g in z.groupby('owner'):
                n=len(g)
                forecasts={'Independent':pmf(n,p,0),'Builder':pmf(n,p,rb),'Owner':pmf(n,p,ro)}
                if t!=2026:forecasts.update({m:joint(g[m]) for m in ['Logit','Forest']})
                for scen in (['observed'] if t!=2026 else ['00','01','10','11']):
                    k=int(g.y.sum()) if t!=2026 else int(sum(int(scen[pending.index(i)]) if i in pending else 1 for i in g.imo))
                    for m,pr in forecasts.items():
                        assert abs(sum(pr)-1)<1e-8
                        out.append(dict(spec=spec,year=t,builder=b,owner=owner,n=n,k=k,scenario=scen,model=m,
                           none=pr[0],all=pr[-1],mean=np.dot(pr,np.arange(n+1)),
                           pmf=' '.join('%.11g'%x for x in pr),rps=np.mean((np.cumsum(pr)[:-1]-(np.arange(n)>=k))**2),
                           brier0=(pr[0]-int(k==0))**2,brierN=(pr[-1]-int(k==n))**2,
                           logloss=-np.log(max(pr[k],1e-12)),abs_count=abs(k-np.dot(pr,np.arange(n+1)))))
    save('owner_folds',folds);save('owner_predictions',out)
    rows=[]
    for (spec,sc,m),s in pd.DataFrame(out).groupby(['spec','scenario','model']):
        for tag,z in [('pooled',s)]+[(str(t),g) for t,g in s.groupby('year')]+[('omit_'+b,s[s.builder!=b]) for b in sorted(s.builder.unique())]:
            rows.append(dict(spec=spec,scenario=sc,model=m,subset=tag,groups=len(z),ships=z.n.sum(),observed=z.k.sum(),
                 predicted=z['mean'].sum(),zero=(z.k==0).sum(),full=(z.k==z.n).sum(),pzero=z.none.sum(),pfull=z['all'].sum(),
                 **{i:z[i].mean() for i in ['rps','brier0','brierN','logloss','abs_count']}))
    save('owner_scores',rows)
    d=pd.DataFrame(rows)
    print(d[(d.subset=='pooled')].round(5).to_string(index=False))
if __name__=='__main__':run()
