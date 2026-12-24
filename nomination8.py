"""Explore the effect of conditioning the replacement set on customer labels.

Run python nomination8.py. To verify the four issuer files too, pass the path
to a folder with the PDF names from nomination8_sources.csv. Reads only local
files. The issuer check is optional. No PDF is distributed.

The source labels give corporate groups as disclosed. The same label does not
establish a common legal charterer, contractual permission or compatibility.
Every label was public before the first delivery in its group. The task is one
job. We average over possible initial designations within a group, then weight
groups equally. The earliest expected quarter rule averages all ties. No observed
order book position or delivery date breaks a tie in this rule.
"""
import csv
import hashlib
from pathlib import Path
import sys
import re
import pandas as pd

HERE = Path(__file__).resolve().parent
KEYS = ['target','builder','owner']


def get(stem):
    return pd.read_csv(HERE / (stem + '.csv'), encoding='utf-8-sig', keep_default_na=False)


def save(stem, records):
    with (HERE / ('nomination8_' + stem + '.csv')).open('w', newline='', encoding='utf8') as fp:
        out = csv.DictWriter(fp, fieldnames=list(records[0]), lineterminator='\n')
        out.writeheader()
        out.writerows(records)


def verify(directory, sources, links):
    import pymupdf
    for v in sources.itertuples():
        path = directory / v.source_file
        assert hashlib.sha256(path.read_bytes()).hexdigest() == v.sha256
        with pymupdf.open(path) as doc:
            p = dict(g18=9,g19=6,g20=7,g23=8)[v.key]
            s = ' '.join(doc[p-1].get_text().split())
            for z in links[links.source==v.key].itertuples():
                q = z.expected[4:] + ' ' + z.expected[:4]
                name = z.customer or ('—' if v.key=='g18' else 'Multinational Oil and Gas Company')
                yard = 'Samsung ' if v.key!='g23' else ''
                needle = f'Hull No. {z.hull} {q} {yard}{z.capacity_m3:,} {name}'
                assert needle in s, needle
            for z in links[links.service_source==v.key].itertuples():
                start = s.split('Delivery of the '+z.service_name+' ',1)[1]
                paragraph = start.split('Upon delivery, the vessel immediately commenced its ',1)
                dt = pd.Timestamp(z.service_date)
                date = f"{dt.strftime('%B')} {dt.day}, {dt.year}"
                assert date in paragraph[0] and len(paragraph[0])<400
                assert 'charter with '+z.customer+'.' in paragraph[1][:65]
            if v.key=='g18':
                assert 'to substitute the GasLog Salem for the GasLog Skagen' in s
            if v.key=='g19':
                assert '12-year time charter agreement with JERA' in ' '.join(doc[1].get_text().split())
        print(v.key, 'verified')


def order_panel():
    p = get('followup').merge(get('owners'),on=['imo','owner'],validate='one_to_one')
    p = p.sort_values(['edition','printed_page','row_on_page'])
    assert len(p)==314 and not p.duplicated(['edition','printed_page','row_on_page']).any()
    assert p.groupby(KEYS).edition.nunique().max()==1
    def increasing(*columns):
        t = list(zip(*columns))
        return int(t==sorted(t))
    rows = []
    for edition,v in p.groupby('edition'):
        ship = v.reported_vessel.str.casefold()
        yard = v.reported_builder.str.casefold()
        rows.append(dict(edition=edition, retained_rows=len(v),
                  vessel_label=increasing(ship), yard_then_vessel=increasing(yard,ship),
                  owner_label=increasing(v.owner), imo=increasing(v.imo)))
    save('order',rows)
    return p


def analyse(p, sources, links):
    assert len(links)==links.imo.nunique()==13
    selected=p[p.owner.isin(['gaslog','gaslog lng services']) & (p.groupby(KEYS).imo.transform('size')>1)]
    assert set(links.imo)==set(selected.imo)
    a=selected.merge(links,on='imo',validate='one_to_one',suffixes=('_list','_issuer'))
    a=a.sort_values(['edition','printed_page','row_on_page'])
    card=get('othersuccess').set_index('imo')
    for s in a.itertuples():
        if s.hull_link=='owners.csv':
            assert s.reported_vessel.endswith(' '+str(s.hull))
        else:
            assert s.hull_link=='othersuccess.csv'
            assert 'hull '+str(s.hull)+'.' in card.loc[s.imo,'locator']
        if s.service_source:
            assert s.service_customer==s.customer and s.service_date[:7]==s.date
            other=card if s.imo in card.index else get('hancross').set_index('imo')
            assert s.service_name.casefold() in other.loc[s.imo,'locator'].casefold()
            assert s.service_date==other.loc[s.imo,'date']
    service=links.set_index('hull').service_date
    assert (pd.Timestamp(service[2262])-pd.Timestamp(service[2274])).days==65
    rows=[]
    for (year,builder,owner),g in a.groupby(KEYS):
        assert g.source_issuer.nunique()==1
        doc = g.source_issuer.iloc[0]
        assert sources.set_index('key').loc[doc,'date'][:7]<g.date.min()
        date=pd.to_datetime(g.date)
        t=12*date.dt.year+date.dt.month
        pool=t-t.min()
        key=g.customer.where(g.customer.ne(''),g.imo.astype(str))
        same=t-t.groupby(key).transform('min')
        assert (same<=pool).all()
        early=g.expected==g.expected.min()
        rows.append(dict(target=year, builder=builder, owner=owner, source=doc,
                  n=len(g),customers_named=int(g.customer.ne('').all()),
                  first_hull=int(g.hull.iloc[0]), earliest_hull=int(g.loc[t.idxmin(),'hull']),
                  uniform_pool=float(pool.mean()), uniform_same=float(same.mean()),
                  listed_pool=int(pool.iloc[0]),listed_same=int(same.iloc[0]),
                  quarter_pool=float(pool[early].mean()),
                  quarter_ties=int(early.sum()), date_span=int(t.max()-t.min())))
    save('groups',rows)
    z=pd.DataFrame(rows)
    out=[]
    for name,g in [('all',z),('named',z[z.customers_named==1])]:
        rec=dict(scope=name,groups=len(g),ships=int(g.n.sum()))
        for c in ('uniform_pool','uniform_same','listed_pool','listed_same','quarter_pool'):
            rec[c]=float(g[c].mean())
        out.append(rec)
    save('checks',out)
    print(pd.DataFrame(out).to_string(index=False))


if __name__=='__main__':
    links=get('nomination8_links')
    sources=get('nomination8_sources')
    if len(sys.argv)>1:
        verify(Path(sys.argv[1]),sources,links)
    analyse(order_panel(),sources,links)

