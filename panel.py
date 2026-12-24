"""Reconstruct the first eligible appearance and dated outcome evidence."""
import argparse, csv, re, hashlib
from pathlib import Path
from collections import Counter,defaultdict
import pymupdf as fitz
import delivery_check as dc
from portfolio import readbook
from model import read,write
def active(f,e):
    lo,hi,xc=[(53,62,513),(62,71,513),(62,71,524),(125,145,525),(65,77,510)][e-2022]
    reg={}
    with fitz.open(f) as doc:
        for po in range(lo,hi+1):
            words=doc[po-1].get_text('words')
            for x,y,_,_,s,*_ in words:
                if not re.fullmatch(r'\d{7}',s) or abs(x%595.275-40)>5:continue
                if po==71 and e in (2023,2024) and x>595:continue
                years=[int(a) for xx,yy,_,_,a,*_ in words if abs(xx-x-xc+40)<6 and abs(y-yy)<5 and re.fullmatch(r'(19|20)\d{2}',a)]
                assert len(years)==1,(e,po,s)
                reg[s]=years[0]
    return reg
def early(f,e):
    reg=[]
    with fitz.open(f) as doc:
        for p in {2020:[18,19],2021:[10],2022:[20,21]}[e]:
            words=doc[p-1].get_text('words')
            for x,y,_,_,i,*_ in words:
                i=i.strip('()')
                if re.fullmatch(r'\d{7}',i) and any(str(e-1)==s and 85<x-u<131 and abs(y-j)<4 for u,j,_,_,s,*_ in words):
                    assert dc.valid_imo(i),(e,p,i)
                    reg.append(i)
    # The 47th delivery for 2020 is FlexFueler 002, a bunker vessel with no IMO in this table.
    assert len(set(reg))==len(reg)==[44,46,68][e-2020],(e,len(reg))
    return reg
def norm(b):
    s=re.sub('[^a-z]','',b.lower())
    for name,prefix in {'Hanwha':['daewoo','hanwha','dsme'],'Samsung':['samsung'],'Hyundai':['hyundai','hdhyundai','hhi','samho'],'Hudong':['hudong'],'Zvezda':['zvezda'],'Dalian':['dalian'],'Jiangnan':['jiangnan'],'Mitsubishi':['mitsubishi'],'Kawasaki':['kawasaki'],'Imabari':['imabari'],'Mitsui':['mitsui']}.items():
        if s.startswith(tuple(prefix)):return name
    return b
def build(igu,giignl,add,oldfile):
    def fname(e):return igu/('IGU_2022_b.pdf' if e==2022 else f'IGU_{e}.pdf')
    books={e:list(readbook(fname(e),e)) for e in range(2022,2027)}
    for e in range(2017,2022):books[e]=[]
    for z in csv.DictReader(open(oldfile,encoding='utf-8-sig')):
        e=int(z['report_year'])
        if e>=2022 or z['repeat_of_identical_row']=='1' or not z['capacity_cbm'] or not z['delivery_year']:continue
        books[e].append((e,int(z['pdf_page']),z['imo'].strip(),z['shipbuilder'],str(z['capacity_cbm']).replace(',',''),int(z['delivery_year'])))
    active_by={e:active(fname(e),e) for e in range(2022,2027)}
    _,ys=dc.load(giignl)
    for e in range(2020,2023):
        for i in early(add/f'GIIGNL_{e}.pdf',e):ys[i].append(e-1)
    seen=set()
    obs=[]
    for e in range(2017,2025):
        t=e+1
        cutoff=max(t+1,2022)
        bk=books[e]
        ids=Counter(z[2] for z in bk)
        work=Counter(norm(b) for _,_,i,b,size,year in bk if year==t and int(size)>=145000)
        for _,pg,i,b,size,year in bk:
            if year!=t or int(size)<145000:continue
            base=norm(b)
            att=active_by[cutoff].get(i)
            delivery=min((j for j in ys[i] if j<cutoff),default=None)
            later=[z[-1] for z in books[cutoff] if z[2]==i and z[-1]>t]
            if not re.fullmatch(r'[0-9]{7}',i) or not dc.valid_imo(i):status='no_id'
            elif ids[i]>1:status='ambiguous'
            elif i in seen:status='repeat'
            else:
                seen.add(i)
                by=(delivery is not None and delivery<=t) or (att is not None and att<=t)
                miss=(delivery is not None and delivery>t) or (att is not None and att>t) or bool(later)
                if by and miss:status='conflict'
                elif by:status='by'
                elif miss:status='miss'
                else:status='unlinked'
            obs.append(dict(edition=e,page=pg,target=t,imo=i,builder=base,m3=int(size),common=int(174000<=int(size)<=180000),load=work[base],evidence_edition=cutoff,delivery=delivery or '',active=att or '',later=min(later,default=''),status=status,y={'by':1,'miss':0}.get(status,'')))
    write('validation_panel',obs)
    for t in range(2018,2026):
        a=[r for r in obs if r['target']==t]
        print(t,len(a),Counter(r['status'] for r in a),Counter(r['builder'] for r in a if r['y']!=''))
        print('issues',[(r['imo'],r['active'],r['delivery'],r['later'])for r in a if r['status'] in ['unlinked','conflict']])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['igu','giignl','add']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--orders',default='igu_old_orderbook.csv')
    a=p.parse_args()
    build(a.igu,a.giignl,a.add,a.orders)
