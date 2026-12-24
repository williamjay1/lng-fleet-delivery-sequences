"""Recreate the IGU 2017-21 orderbook transcription, without any fleet outcomes.

Usage: python -B extract_igu.py [--raw-dir DIR] [--out-dir DIR]
Requires PyMuPDF (tested with 1.28.2). Keep PDFs named IGU_YYYY.pdf in raw-dir.
Every printed row survives, including exact repeats, unknown IMO, and conflicts.
The 'Delivery Year' column is a schedule in these appendices. An orderbook
snapshot is a stock of orders, not a series of contract dates or realized dates.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import re
from collections import Counter
import pymupdf as fitz

HERE=Path(__file__).resolve().parent
RAW=Path(".")
SOURCES={
    2017: "https://www.datocms-assets.com/146580/1736937996-igu-world-lng-report-2017.pdf",
    2018: "https://www.datocms-assets.com/146580/1736937940-2018-world-lng-report-27th-world-gas-conference-edition.pdf",
    2019: "https://www.datocms-assets.com/146580/1736937901-igu-world-lng-report-2019.pdf",
    2020: "https://www.datocms-assets.com/146580/1736938273-2020-world-lng-report.pdf",
    2021: "https://www.datocms-assets.com/146580/1756395988-world-lng-report-2021-compressed.pdf",
    2022: "https://www.datocms-assets.com/146580/1736938459-world-lng-report-2022.pdf",
}
CHECKSUMS={
 2017:'30c5dc919261bdc1a1b51ded86f9082a0abe4e727daa95cb9e534ecac013ed44',
 2018:'7cde687aa4b9a2e793060bf04ea4fd09dc70cf480a312e19f38ac598f616194e',
 2019:'aeb0cc712744baf60983717531e670e445586c333679a5cb24bd446028202e0a',
 2020:'3a488c8a962394a151485a0ebde167938b71c0712d44f9c860734bbc6e3d8446',
 2021:'0c9f69a6c9ac5fbf57169e0d9fc5d7528410a05ee624e8cd9d3aa5e5ab49a606',
 2022:'5b2443bbc45a6fe9b7de778b2d4c423ca5c9e049cbeb60171ac7afc94f905fc8',
}
def fp(y):
    return RAW/f'IGU_{y}.pdf'

PLAN = { # appendix, first/last printed page, observation date, main-text PDF page, reported total
 2017:(7,89,92,'2016-12-31',44,121), 2018:(7,95,98,'2017-12-31',45,106),
 2019:(6,120,123,'2018-12-31',32,118), 2020:(4,119,123,'2019-12-31',29,126),
 2021:(4,129,133,'2020-12-31',31,130), 2022:(4,126,132,'2022-04-30',27,216),
}
def pages(y):
    app,lo,hi,*_=PLAN[y]
    with fitz.open(fp(y)) as pdf:
        for printed in range(lo,hi+1):
            single = y<2019
            pdfpage = printed+2 if single else printed//2 + (0 if y==2022 else 2 if y==2019 else 1)
            p=pdf[pdfpage-1]
            right=not single and printed%2==1
            filt = lambda x: single or (x>=p.rect.width/2)==right
            words = [w for w in p.get_text('words') if filt(w[0])]
            paths = [t for t in p.get_drawings() if 420<t['rect'].width<540 and filt(t['rect'].x0)]
            assert any(w[4]==str(printed) and w[1]>750 for w in words)
            assert any('Orderbook' in w[4] or 'orderbook' in w[4] for w in words)
            yield printed,pdfpage,words,paths
EARLY=('vessel_name','shipowner','shipbuilder','vessel_type','delivery_year','capacity_raw','propulsion','imo_raw')
LATE=('imo_raw','vessel_name','shipowner','shipbuilder','capacity_raw','propulsion','delivery_year')
def rows(y):
    app,lo,hi,snapshot,mainpage,total=PLAN[y]
    labels = EARLY if y<=2019 else LATE
    for printed,pdfpage,words,paths in pages(y):
        header, *bodies=sorted((t for t in paths if len(t['items'])>=len(labels)),key=lambda t:t['rect'].y0)
        cols=[r[1] for r in header['items']]
        assert len(cols)==len(labels)
        edges=sorted({round(it[1].y1,1) for t in bodies for it in t['items'][::len(labels)]})
        # First record in these two volumes is unshaded. The last row
        # on printed page 92 (2017) is unshaded too, after the last box.
        if y==2017 and printed==92:
            edges.append(550.0)
        if y<=2018 and printed==lo:
            edges.insert(0,min(t['rect'].y0 for t in bodies))
        top=header['rect'].y1
        assert not any(w[1]>edges[-1] and re.fullmatch('[0-9]{4,7}',w[4]) for w in words)
        assert not any(w[1]>edges[-1] and w[4]=='Unknown' for w in words)
        for seq,bottom in enumerate(edges,1):
            ws=[w for w in words if top<=(w[1]+w[3])/2<bottom]
            ws.sort(key=lambda w:(round(w[1]/3),w[0]))
            cells=[' '.join(w[4] for w in ws if col.x0<=(w[0]+w[2])/2<col.x1) for col in cols]
            d=dict(zip(labels,cells))
            assert d['vessel_name'] and d['shipbuilder'], (y,printed,seq)
            assert sum(len(c.split()) for c in cells)==len(ws), (y,printed,seq)
            assert not d['delivery_year'] or re.fullmatch('20[12][0-9]', d['delivery_year'])
            assert not d['capacity_raw'] or d['capacity_raw'].replace(',','').isdecimal()
            assert d['imo_raw'] in ('','Unknown') or re.fullmatch('[0-9]{7}',d['imo_raw'])
            i=d['imo_raw']
            imo=i if re.fullmatch('[0-9]{7}',i) else ''
            valid=int(bool(imo) and sum(int(c)*(7-k) for k,c in enumerate(imo[:6]))%10==int(imo[-1]))
            cap=d['capacity_raw'].replace(',','')
            yield dict(report_year=y,snapshot_year=snapshot[:4],snapshot_date=snapshot,appendix=app,
                    pdf_page=pdfpage,printed_page=printed,row_on_page=seq,imo=imo,
                    imo_raw=i,imo_valid=valid,vessel_name=d['vessel_name'],shipowner=d['shipowner'],
                    shipbuilder=d['shipbuilder'],capacity_cbm=cap if cap.isdecimal() else '',
                    delivery_year=d['delivery_year'],vessel_type=d.get('vessel_type',''),
                    propulsion=d['propulsion'],capacity_raw=d['capacity_raw'])
            top=bottom

NOTES={
 2017:'End-2016 inferred from shipping chapter, PDF p.44 (printed p.42). The appendix title is undated. Two repeated IMO rows.',
 2018:'Snapshot and year from appendix heading.',
 2019:'Snapshot and year from appendix heading.',
 2020:'One missing delivery year, 35 missing capacities, nine absent IMOs and one invalid check digit. Original blank fields retained.',
 2021:'Appendix p.129 and shipping chapter refer to year-end 2020 despite contents page. Total 130 in chapter, 136 rows in appendix. Seven identical IMO repeats on p.132.',
 2022:'End-April 2022. Three IMO numbers have conflicting delivery years across pp.127, 128 and 132. Unknown IMO labels retained.',
}

def write_csv(out,name,records):
    with (out/name).open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

def main(out):
    records=[]
    sources=[]
    for y,(app,lo,hi,snapshot,mainpage,total) in PLAN.items():
        if y>=2022:continue
        f=fp(y)
        sha=hashlib.sha256(f.read_bytes()).hexdigest()
        assert sha==CHECKSUMS[y], f'Unexpected source PDF for {y}'
        rs=list(rows(y))
        assert len(rs)==(136 if y==2021 else total)
        valid=Counter(r['imo'] for r in rs if r['imo_valid'])
        conflicts={imo for imo,n in valid.items() if n>1 and
                   len({r['delivery_year'] for r in rs if r['imo']==imo})>1}
        seen=set()
        for r in rs:
            key=tuple(r[k] for k in EARLY)
            r['imo_count_in_edition']=valid[r['imo']] if r['imo_valid'] else ''
            r['repeat_of_identical_row']=int(key in seen and r['imo_valid'])
            r['conflicting_delivery_year']=int(r['imo'] in conflicts)
            seen.add(key)
        sources.append(dict(report_year=y,publisher='International Gas Union',
            report_title=f'{y} World LNG Report'+(' (27th World Gas Conference Edition)' if y==2018 else ''),
            snapshot_date=snapshot,appendix=app,pdf_first=rs[0]['pdf_page'],pdf_last=rs[-1]['pdf_page'],
            printed_first=lo,printed_last=hi,main_text_pdf_page=mainpage,main_text_total=total,
            printed_rows=len(rs),valid_imo_rows=sum(valid.values()),distinct_valid_imo=len(valid),
            conflicting_imo_ids=len(conflicts),missing_capacity=sum(not r['capacity_cbm'] for r in rs),
            missing_delivery_year=sum(not r['delivery_year'] for r in rs),
            url=SOURCES[y],filename=f.name,bytes=f.stat().st_size,sha256=sha,notes=NOTES[y]))
        print(y,len(rs),sum(valid.values()),len(valid),len(conflicts))
        records.extend(rs)
    out.mkdir(exist_ok=True,parents=True)
    write_csv(out,'igu_old_orderbook.csv',records)
    write_csv(out,'igu_old_sources.csv',sources)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir',type=Path,default=RAW)
    parser.add_argument('--out-dir',type=Path,default=HERE)
    args=parser.parse_args()
    RAW=args.raw_dir
    main(args.out_dir)

