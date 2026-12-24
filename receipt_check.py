"""Second pass over later listings. Distinguish handover dates from fleet entry and indexed build years."""
from owner_tests import sample, read, save, calc
from owner_bounds import bounds
from pathlib import Path
import pandas as pd
def run():
    p=sample().dropna(subset='y')
    a=read('owner_late')
    b=read('receipt_additions')
    assert set(b.imo)<=set(a.imo) and b.imo.is_unique
    original=a[a.verified_later_delivery==1]
    direct=set(original.imo)|set(b[b.event=='delivery'].imo)
    second=direct|set(b.imo)
    proxy=second|set(a[a.evidence=='build_year_only'].imo)
    out=[];lim=[]
    for tag,ids in [('confirmed',direct),('fleet_entry',second),('incl_database',proxy)]:
        unknown=p.imo.isin(set(a.imo)-ids)
        assert unknown.sum()==46-len(ids)
        out.append(calc(p[~unknown],tag,full=True))
        lim.extend(bounds(p,unknown,tag))
    save('receipt_check',out);save('receipt_bounds',lim)
    print(pd.DataFrame(out)[['design','ships','groups','pairs','mixed','mixed_mean','mixed_two','neither','neither_mean','neither_two']].round(5).to_string(index=False))
    print(pd.DataFrame(lim).query("spec=='confirmed'").to_string(index=False))
    for k,g in read('forward_results').groupby('issuer'):
        print(k,len(g),int(g.confirmed_by_cutoff.sum()),int(g.quarter_main.sum()),int(g[g.quarter_main==1].by_quarter_end.sum()))
if __name__=='__main__':run()
