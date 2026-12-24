"""Recover shipowner labels at scheduling. No current owner or subsequent year is used for classification.
Provide --early (2017 to 2021 IGU) and --recent (2022 to 2024 IGU) directories to rebuild.
"""
from pathlib import Path
import csv,sys,re,hashlib,argparse
from collections import Counter
import pymupdf as fitz
import extract_igu as src
from portfolio import readbook
HERE=Path(__file__).resolve().parent
def read(n):
    with (HERE/n).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def norm(t):
    s=' '.join(t.casefold().split())
    return '' if s in ('unknown','0','') else s
def recent(path,e):
    base=list(readbook(path,e))
    rows=[]
    with fitz.open(path) as f:
        start,end={2022:(63,66),2023:(71,75),2024:(71,77)}[e]
        for pg in range(start,end+1):
            words=f[pg-1].get_text('words')
            for half in [0,1]:
                if (e!=2022 and pg==start and not half) or (half and e!=2023 and pg==end):continue
                data=[(x-half*595.275,y,s) for x,y,_,_,s,*_ in words if half*595.275<=x<(half+1)*595.275 and 96<y<796]
                years=sorted((y,int(s)) for x,y,s in data if abs(x-517)<4 and re.fullmatch('20[0-9]{2}',s))
                for j,(top,year) in enumerate(years):
                    btm=years[j+1][0]-2 if j+1<len(years) else min(796,top+50)
                    def cell(a,b):
                        z=sorted(((x,y,s) for x,y,s in data if top-2<=y<btm and a<=x<b),key=lambda u:(round((u[1]-top)/4),u[0]))
                        return ' '.join(s for _,_,s in z)
                    imo=cell(33,70)
                    name=cell(95,208);owner=cell(208,332)
                    cap=cell(417,460).replace(',','')
                    assert base[len(rows)]==(e,pg,imo,cell(332,417),cap,year)
                    rows.append(dict(imo=imo,vessel_name=name,shipowner=owner,pdf_page=pg,printed_page=2*pg+half if e==2022 else 2*pg-2+half,row_on_page=j+1,shipbuilder=cell(332,417),capacity_cbm=cap,delivery_year=str(year)))
    assert len(rows)==len(base)
    return rows
def extract(early,recentdir):
    src.RAW=early
    sources={x['key']:x for x in read('sources.csv')}
    pan=read('validation_panel.csv')
    data=[]
    for e in range(2017,2025):
        d=sources['ig'+str(e)[2:]]
        path=(early if e<2022 else recentdir)/d['source_file']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==d['original_sha256']
        records=list(src.rows(e)) if e<2022 else recent(path,e)
        for v in pan:
            if v['edition']!=str(e) or v['status'] in ['repeat','no_id','ambiguous']:continue
            u=[a for a in records if str(a['pdf_page'])==v['page'] and a['imo']==v['imo'] and a['delivery_year']==v['target'] and a['capacity_cbm']==v['m3']]
            assert len({(a['shipowner'],a['shipbuilder'],a['vessel_name']) for a in u})==1,(e,v,u)
            a=u[0]
            data.append(dict(imo=v['imo'],edition=e,source=d['key'],pdf_page=v['page'],printed_page=a['printed_page'],row_on_page=a['row_on_page'],reported_vessel=a['vessel_name'],reported_builder=a['shipbuilder'],reported_owner=a['shipowner'],owner=norm(a['shipowner'])))
    assert len(data)==len(set(a['imo'] for a in data))==331
    with (HERE/'owners.csv').open('w',encoding='utf8',newline='') as f:
        c=csv.DictWriter(f,fieldnames=data[0]);c.writeheader();c.writerows(data)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--early',type=Path);p.add_argument('--recent',type=Path)
    opt=p.parse_args()
    if opt.early or opt.recent:
        assert opt.early and opt.recent
        extract(opt.early,opt.recent)
    d=read('owners.csv')
    assert all(norm(x['reported_owner'])==x['owner'] for x in d)
    assert len(set(x['imo'] for x in d))==len(d)==331
    print(Counter(x['edition'] for x in d))

