"""Link daily delivery checks and financial components without imputing a counterfactual."""
from exercise9 import read,groups,R
from itertools import permutations,combinations
from decimal import Decimal
import pandas as pd
def output(data,k):
    pd.DataFrame(data).to_csv(R/(k+'.csv'),index=False,lineterminator='\n')
def run():
    x=read('transaction_events')
    s=read('transaction_sources')
    prior=read('contract_sources')
    assert set(x.source)<=set(s.key)|set(prior.key)|{'P'}
    assert s.key.is_unique and s.url.str.startswith('https://').all()
    assert set(read('capital21_clients').source)<=set(s.key)
    links=pd.concat([read('client_links'),read('capital21_clients')]).set_index('imo')
    assert links.index.is_unique
    dd=read('othersuccess').set_index('imo')
    service=read('capital_service')
    assert all(dd.loc[z.imo,'date']==z.delivery_date==z.charter_start_date for z in service.itertuples())
    for z in read('capital21_clients').itertuples():
        assert dd.loc[z.imo,'date']==s.set_index('key').loc[z.source,'date']
    for k,date in [(9918145,'2023-01-12'),(9918157,'2023-02-16'),(9922988,'2023-04-28')]:
        assert dd.loc[k,'date']==date
    rows=[]
    for a,ids,t in groups():
        if a.cohort!='panel' or not ((a.owner=='capital gas' and a.target in (2021,2024)) or
           (a.target==2023 and set(ids)=={9918145,9918157,9922988})):continue
        dates=pd.to_datetime(dd.loc[ids,'date'])
        dur=(dates-dates.min()).dt.days.to_list()
        labels=links.loc[ids,'customer'].to_list()
        issuer=links.loc[ids[0],'family']
        for i,j in combinations(range(len(ids)),2):
            A=list(permutations(range(len(ids)),2))
            B=[(m,n) for m,n in A if labels[m]==labels[i] and labels[n]==labels[j]]
            def joint(z):return min(dur[m]+dur[n] for m,n in z)
            independent=sum(min(dur[m] for m in range(len(ids)) if labels[m]==labels[k]) for k in (i,j))-2*min(dur)
            gain=joint(B)-joint(A)
            assert independent>=0 and gain>=0
            rows.append(dict(issuer=issuer,year=a.target,first=ids[i],second=ids[j],first_date=dd.loc[ids[i],'date'],
                second_date=dd.loc[ids[j],'date'],separate_days=independent,joint_days=gain,
                separate_only=int(independent>0 and gain==0),joint_only=int(independent==0 and gain>0)))
    assert len(rows)==12
    output(rows,'day_checks')
    def item(key,field,kind='observation'):
        subset=x[(x.source==key)&x[kind].str.startswith(field)]
        assert len(subset)==1,(key,field)
        return Decimal(str(subset.usd.iloc[0]))
    def cost(label):return item('c10h2',label,'evidence')
    f=[]
    def record(event,metric,value,meaning):
        f.append(dict(event=event,metric=metric,usd=value,interpretation=meaning))
    record('Gallant','Gross preparation',cost('Preparation')+cost('Additional'),'Rounded outlays across two periods')
    assert '50 percent' in x[x.evidence=='Additional preparation and recovery'].observation.iloc[0]
    record('Gallant','Retained on second tranche',cost('Additional')*Decimal('0.50'),'Approximate. Separate from hire and compensation on the first tranche')
    record('Gallant','First recovery less half of reported outlay',cost('First recovery')-cost('Preparation')/2,'Unreconciled bases, no implied net cost')
    record('Gallant','Comparative revision',item('c10h3','FY2022')-item('c10h2','Related party revenue','evidence'),'FY2022 as printed one year later less original')
    for yr in ['2024','2025']:
        half=item('c10b5','H1 '+yr)
        third=item('c10c5','Q3 '+yr)
        nine=item('c10c5','9M '+yr)
        full=item('c10h5','FY'+yr)
        assert abs(half+third-nine)<=1000
        record('Gallant '+yr,'H1 plus Q3 less 9M',half+third-nine,'Related party revenue. Rounding check')
        record('Gallant '+yr,'Full year less 9M',full-nine,'Related party revenue. Annual and interim reporting bases differ')
    vals=x[(x.source=='c10gn')&x.amount_basis.str.startswith('USD deducted')]
    assert len(vals)==2
    record('Khannur','Two deductions',sum(Decimal(str(v)) for v in vals.usd),'Disputed deductions only. Excludes claims, awards and new hire')
    output(f,'account_checks')
    print('Same size pairs',len(rows),'financial bridges',len(f))
if __name__=='__main__':run()
