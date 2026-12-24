"""Reconstruct the archived order book cells. Requires PyMuPDF."""
from pathlib import Path
import re,csv,argparse,hashlib
import delivery_check as dc
from collections import Counter,defaultdict
import pymupdf as fitz
def readbook(path,ed):
    doc=fitz.open(path)
    first,last,offset,yx,bx,cx={
      2022:(63,66,0,517,335,420),2023:(71,75,1,517,335,420),2024:(71,77,1,517,335,420),
      2025:(146,155,0,523,294,412),2026:(78,82,0,466,270,367)}[ed]
    for po in range(first,last+1):
        pg=doc[po-1]
        for half in ([0] if ed==2025 else [0,1]):
            if (po==first and half<offset) or ((ed,po) in [(2022,66),(2024,77)] and half==1):continue
            data=[(x-half*595.275,y,s) for x,y,_,_,s,*_ in pg.get_text('words')
                   if half*595.275<=x<(half+1)*595.275 and 96<y<796]
            anchors=sorted((y,int(s)) for x,y,s in data if abs(x-yx)<4 and re.fullmatch('20[0-9]{2}',s))
            for j,(h,year) in enumerate(anchors):
                stop=anchors[j+1][0]-2 if j+1<len(anchors) else min(796,h+50)
                cells=sorted(((x,y,s) for x,y,s in data if h-2<y<stop),key=lambda u:(round((u[1]-h)/4),u[0]))
                def field(l,r):
                    return ' '.join(s for x,y,s in cells if l<=x<r)
                imo=field(33,70)
                builder=field(bx-3,cx-3)
                capacity=field(cx-3,cx+40).replace(",","")
                yield (ed,po,imo,builder,capacity,year)
    doc.close()

