"""Audit the 46 annual misses based solely on a later order book at the evidence date.

Run python owner_late.py for offline reproduction from published extracts.
Add --raw-root DIRECTORY to verify original reports (recursive search by basename
and SHA-256). Neither run changes the original endpoint. Evidence is retrospective.
A reported build year is a weaker proxy and is never counted as a delivery date.
"""
from pathlib import Path
import argparse, csv, hashlib, re
from collections import Counter
import owner_tests as ot
from registry_review import build_year

HERE = Path(__file__).resolve().parent
# IMO: (name in delivery list, GIIGNL edition, PDF page, IGU 2026 active year, PDF page).
# Only the late side of the target is common to both sources for LNG Geneva.
ANNUAL = {
    '9892121': ('Wen Cheng', 2024, 26, 2023, 76),
    '9892133': ('LNG Geneva', 2024, 26, 2024, 71),
    '9904546': ('Aleksey Kosygin', 2026, 20, 2025, 77),
    '9956953': ('MOL Azure', 2026, 20, 2025, 76),
    '9947512': ('New Oasis', 2026, 21, 2025, 76),
    '9946362': ('Zoe Knutsen', 2026, 21, 2025, 77),
    '9976915': ('Umm Swayyah', 2026, 20, 2025, 76),
}
# Issuer notices use Chinese names and series position. Match them to scheduled
# Dalian hull numbers and to IMO-specific English names in registry_facts.csv.
RECEIPTS = {
    '9970662': ('SEA NAVIGATOR', 'G175K-2', '2026-01-28', 'c2rec.pdf',
                'CMES 2026[008] p. 1 opening two paragraphs',
                'https://static.cninfo.com.cn/finalpage/2026-01-30/1224955451.PDF',
                'ed68e50a5c9db3b129c081e936607947038360fc8fb1466c2a36c7ebfb7b31da'),
    '9989118': ('SEA CREATION', 'G175K-3', '2026-06-30', 'CMES_20260701.html',
                'CMES 2026[042] opening two paragraphs', 'cmrec',
                'e72150807d8b65208c85208897b273fcdaa3c64588cc075bd156807419731064')
}

def read(name):
    with (HERE/name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def verify(root, sources, late):
    import pymupdf
    import panel
    import delivery_check as dc
    def locate(name, sha):
        for f in root.rglob(Path(name).name):
            if hashlib.sha256(f.read_bytes()).hexdigest()==sha:
                return f
        raise FileNotFoundError('Missing or changed original: '+name)
    def source(k):
        row=sources[k]
        return locate(row['source_file'],row['original_sha256'])
    ids=set(late.imo)
    for yr in range(2023,2027):
        book=list(panel.readbook(source('ig'+str(yr)[2:]),yr))
        for x in late[late.evidence_edition==yr].itertuples():
            assert any(r[2]==x.imo and r[-1]==x.later for r in book)
    active=panel.active(source('ig26'),2026)
    assert ids.intersection(active)==set(ANNUAL)
    with pymupdf.open(source('ig26')) as doc:
        for i,(_,_,_,year,p) in ANNUAL.items():
            assert active[i]==year and i in doc[p-1].get_text()
    found={}
    for e in range(2023,2027):
        with pymupdf.open(source('g'+str(e)[2:])) as doc:
            for page,t,b,s in dc.PAGES[e]:
                for item in dc.extract(doc[page-1],e,t,b,s):
                    if item.imo in ids:
                        assert item.imo not in found
                        found[item.imo]=(e,page)
    assert found=={i:(r[1],r[2]) for i,r in ANNUAL.items()}
    for i,(_,_,day,name,_,_,sha) in RECEIPTS.items():
        path=locate(name,sha)
        if path.suffix=='.pdf':
            with pymupdf.open(path) as doc:
                txt=doc[0].get_text()
        else:
            txt=re.sub('<[^>]+>','',path.read_text(encoding='utf-8-sig'))
        y,m,d=map(int,day.split('-'))
        txt=re.sub(r'\s+','',txt)
        assert f'{y}年{m}月{d}日' in txt and ('海瀚' if i=='9970662' else '海创') in txt
    print('Original reports and both receipt notices verified.')

def run(raw_root=None):
    data=ot.sample().dropna(subset=['y']).copy()
    data['y']=data.y.astype(int)
    late=data[(data.y==0)&data.delivery.isna()&data.active.isna()]
    assert len(data)==314 and len(late)==46 and (late.later>late.target).all()
    assert set(ANNUAL).isdisjoint(RECEIPTS) and set(ANNUAL).union(RECEIPTS)<=set(late.imo)
    src={r['key']:r for r in read('sources.csv')}
    if raw_root: verify(raw_root,src,late)
    registry={r['imo']:r for r in read('registry_facts.csv') if r['imo']}
    rows=[]
    for x in late.itertuples():
        i=x.imo
        rec=registry.get(i)
        yr=build_year(rec,False) if rec else None
        if yr is not None: assert yr>x.target
        row=dict(imo=i,target=x.target,reported_vessel=x.reported_vessel,reported_owner=x.reported_owner,
                 schedule_key=x.source,schedule_pdf_page=x.page,
                 relisted_key='ig'+str(x.evidence_edition)[2:],relisted_year=int(x.later),
                 delivery_key='',delivery_pdf_page='',delivery_name='',delivery_year='',
                 active_key='',active_pdf_page='',active_year='',annual_years_differ='',
                 receipt_date='',receipt_source_key_or_url='',receipt_locator='',receipt_sha256='',
                 registry_facts_order=rec['order'] if rec else '',registry_name=rec['vessel_name'] if rec else '',
                 registry_url=rec['vf_url'] if rec else '',registry_build_year=yr or '',
                 evidence='build_year_only' if yr else 'no_dated_match',verified_later_delivery=0)
        if i in ANNUAL:
            name,e,p,active,ap=ANNUAL[i]
            assert min(active,e-1)>x.target
            row.update(delivery_key='g'+str(e)[2:],delivery_pdf_page=p,delivery_name=name,delivery_year=e-1,
                       active_key='ig26',active_pdf_page=ap,active_year=active,annual_years_differ=int(e-1!=active),
                       evidence='annual_delivery_and_active_lists',verified_later_delivery=1)
        if i in RECEIPTS:
            name,hull,day,_,loc,key,sha=RECEIPTS[i]
            assert hull in x.reported_vessel and name==rec['vessel_name'] and int(day[:4])>x.target
            row.update(receipt_date=day,receipt_source_key_or_url=key,receipt_locator=loc,
                       receipt_sha256=sha,evidence='issuer_receipt',verified_later_delivery=1)
        for k in ('schedule_key','relisted_key','delivery_key','active_key'):
            assert not row[k] or row[k] in src
        rows.append(row)
    with (HERE/'owner_late.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    print(Counter(r['evidence'] for r in rows))
    for label,weak in [('delivery_or_receipt',False),('add_build_year_proxy',True)]:
        keep={r['imo'] for r in rows if r['verified_later_delivery'] or (weak and r['registry_build_year'])}
        a=data[~data.imo.isin(late.imo)|data.imo.isin(keep)]
        z=ot.calc(a,label)
        print({k:z[k] for k in ('design','ships','pairs','mixed','mixed_mean','mixed_two','neither','neither_mean','neither_two')})

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-root',type=Path)
    run(parser.parse_args().raw_root)
