"""Rebuild the historical cohort extractions from publisher PDFs."""
import re,sys,hashlib
import pymupdf as pdf
from pathlib import Path
import extract_igu as e
import panel, gtt
from owner_tests import save,read
import pandas as pd
def old(path):
    with pdf.open(path) as a:
        for page in [93,94,95,96,97]:
            z=[(x,y,s) for x,y,_,_,s,*_ in a[page-1].get_text('words') if y>(156 if page==93 else 100)]
            anchors=sorted((y,s) for x,y,s in z if 345<x<360 and re.fullmatch('20[12][0-9][*]?',s))
            for idx,(mid,yr) in enumerate(anchors):
                if int(yr[:4])>2017:continue
                l=mid-9 if not idx else .5*(mid+anchors[idx-1][0])
                u=mid+9 if idx+1==len(anchors) else .5*(mid+anchors[idx+1][0])
                def col(left,right):
                    return ' '.join(s for x,y,s in z if l<=y<u and left<=x<right)
                yield dict(edition=2015,page=page,row=idx+1,ship=col(40,161),label=col(161,221),yard=col(221,276),
                 target=int(yr[:4]),marked=int('*' in yr),m3=col(388,445).replace(',',''),imo=col(495,545))
def hist(root):
    root=Path(root)
    e.RAW=root/'20261215_validation/IGU_old'
    items=list(old(root/'20261224_R7/igu15.pdf'))
    for t in e.rows(2017):
        if t['delivery_year']=='2017':
            items.append(dict(edition=2017,page=t['pdf_page'],row=t['row_on_page'],ship=t['vessel_name'],label=t['shipowner'],yard=t['shipbuilder'],target=2017,marked='',m3=t['capacity_cbm'],imo=t['imo']))
    p=root/'20261214_RTBM'
    years=panel.active(p/'IGU_2022_b.pdf',2022)
    names=gtt.active_names(p/'IGU_2026.pdf')
    dates=gtt.supplier(root/'20261224_delivery/gtt.html')
    for t in items:
        i=t['imo']
        b=panel.norm(t['yard'].replace('Kawaski','Kawasaki'))
        page,v=names.get(i,('',''))
        d=dates.get(gtt.normalize(v),[])
        z=d[0] if len(d)==1 else {}
        t.update(builder=b,active22=years.get(i,''),name26=v,page26=page,candidates=len(d),**{j:z.get(j,'') for j in gtt.RAW})
    save('history_all',items)
if __name__=='__main__':hist(sys.argv[1])
