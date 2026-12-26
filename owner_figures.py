"""Vector figures. Dependencies and instructions are in README.md."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import scienceplots
import pandas as pd
import numpy as np
from matplotlib.patches import Rectangle
from matplotlib import rcParams
from datetime import datetime
import os

plt.style.use(['science','nature','no-latex'])
rcParams.update({'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
        'font.family':'DejaVu Sans','font.size':7.4,'axes.linewidth':.55,
        'axes.spines.top':False,'axes.spines.right':False,
        'xtick.top':False,'ytick.right':False,'xtick.direction':'out','ytick.direction':'out',
        'xtick.minor.visible':False,'ytick.minor.visible':False,'axes.unicode_minus':True,
        'mathtext.fontset':'dejavusans','savefig.bbox':None,'svg.hashsalt':'LNGfleet1'})
blue='#126088'; rust='#B74716'; ink='#192B37'; grey='#536673'; light='#DCE5E9'; sky='#C8E1EA'
rcParams.update({'axes.labelcolor':ink,'text.color':ink,'axes.edgecolor':grey,'xtick.color':grey,'ytick.color':grey})
def R(name):return pd.read_csv(name+'.csv')
def canvas(height):
    return plt.figure(figsize=(183/25.4,height/25.4),facecolor='white',dpi=180)
def label(f,x,y,l,t):
    f.text(x,y,l,fontweight='bold',size=10,va='center',color='#101010')
    f.text(x+.034,y,t,fontweight='bold',size=8.6,va='center',color='#101010')
def export(f,i):
    stem='Legacy_Figure_'+str(i)
    for ax in f.axes:
        ax.tick_params(which='major',length=2.1,width=.5,pad=3,labelsize=7.3)
    f.canvas.draw()
    rr=f.canvas.get_renderer()
    import matplotlib.text as mt
    boxes=[]
    for t in f.findobj(mt.Text):
        if not t.get_visible() or not t.get_text().strip():continue
        box=t.get_window_extent(rr)
        if box.width<=1 or box.height<=1:continue
        assert t.get_fontsize()>=6.5,(stem,t.get_text())
        assert box.x0>0 and box.y0>0 and box.x1<f.bbox.x1 and box.y1<f.bbox.y1,(stem,t.get_text(),box)
        for txt,b in boxes:
            assert not b.overlaps(box),(stem,txt,t.get_text())
        boxes.append((t.get_text(),box))
    print(stem,len(boxes),'text boxes, no overlaps')
    f.savefig(stem+'.pdf',metadata={'Creator':'Matplotlib','CreationDate':None})
    f.savefig(stem+'.svg',metadata={'Date':None})
    if os.getenv('PREVIEW'):f.savefig(stem+'_proof.png',dpi=165)
    f.savefig(stem+'.png',dpi=1200)
    plt.close(f)

def fig1():
    d=R('robust8_uncertainty')
    g=R('robust8_groups').query("metric=='calendar' & cohort=='panel' & low_imo_slot!=1")
    f=canvas(110)
    label(f,.015,.95,'a','Time advantage of the first listed ship')
    label(f,.537,.95,'b','When the rules select different ships')
    ax=f.add_axes([.16,.19,.319,.606])
    ax.set_xlim(-3.3,3.55);ax.set_ylim(-.6,7.35)
    ax.spines['left'].set_visible(False)
    ax.axvline(0,color='#879BA6',lw=.8,ls=(0,(2,2)),zorder=0)
    for k,(key,text) in enumerate([('all','All groups\n(n = 85)'),('yes','Numbered\n(n = 64)'),('no','Other labels\n(n = 21)')]):
        for term,delta,col,mark in [('diff_uniform',.32,blue,'o'),('diff_imo',-.32,rust,'s')]:
            u=d.query('visible==@key and contrast==@term').iloc[0]
            y=6.2-k*2.7+delta
            ax.plot([u.owner_p025,u.owner_p975],[y,y],color=col,lw=1.15,solid_capstyle='round')
            ax.plot(u['mean'],y,marker=mark,color=col,mec='white',mew=.55,ms=5.5)
        ax.text(-3.55,6.2-k*2.7,text,va='center',ha='right',size=7.4)
    ax.set_xticks(range(-3,4));ax.set_yticks([])
    ax.set_xlabel('Comparator minus first listed (months)',size=7.6,labelpad=6)
    for x,col,mark,lab in [(.033,blue,'o','Uniform choice'),(.258,rust,'s','Lowest IMO')]:
        f.add_artist(plt.Line2D([x],[.866],transform=f.transFigure,marker=mark,ms=5,color=col))
        f.text(x+.016,.866,lab,va='center',size=7.5)
    ax=f.add_axes([.606,.19,.366,.606])
    ax.set_xlim(-.9,21.9);ax.set_ylim(-9.8,20)
    ax.set_yticks([-8,-4,0,4,8,12,16,20])
    ax.set_ylabel('Lowest IMO minus first listed (months)',size=7.4,labelpad=5)
    ax.axhline(0,c=grey,lw=.6)
    ax.set_xticks([])
    for start,k in [(0,1),(12,0)]:
        vals=np.sort(g.loc[g.numbered.eq(k),'diff_imo'].values)[::-1]
        assert len(vals)==10
        x=np.arange(len(vals))+start
        ax.bar(x,vals,width=.74,color=[blue if v>0 else rust for v in vals],linewidth=0,zorder=3)
    for x,lab in [(.694,'Numbered'),(.885,'Other labels')]:
        f.text(x,.868,lab,ha='center',va='center',weight='bold',size=7.6)
        f.text(x,.129,'10 programmes',ha='center',size=7.1,color=grey)
    f.text(.79,.058,'One bar per programme',ha='center',size=7.5)
    export(f,1)

def fig2():
    z=R('nomination8_links').merge(R('followup'),on='imo',validate='one_to_one').query("target==2020").sort_values('hull')
    assert list(z.hull)==[2262,2274,2300,2301]
    f=canvas(96)
    label(f,.015,.943,'a','One order book, three charter customers')
    for x,t in [(.051,'Hull'),(.145,'Customer'),(.88,'Delivery')]:f.text(x,.827,t,weight='bold',size=7.4)
    ax=f.add_axes([.3,.472,.54,.32]);ax.set_xlim(3.35,13.65);ax.set_ylim(-.5,3.5)
    for x0,l in [(5,'Q2 2020'),(8,'Q3 2020'),(11,'Q4 2020'),(13,'2021')]:
        ax.text(x0,3.95,l,ha='center',va='center',weight='bold',size=7.4)
    ax.set_axis_off()
    for i,(_,v) in enumerate(z.iterrows()):
        y=3-i;fy=.472+(y+.5)*.08
        f.text(.051,fy,str(v.hull),va='center',size=7.7)
        f.text(.145,fy,v.customer,va='center',size=7.7)
        day=datetime.strptime(v.date,'%Y-%m')
        f.text(.88,fy,day.strftime('%b %Y'),va='center',size=7.7)
        xx=int(v.expected[-1])*3-1
        ax.hlines(y,3.5,13.5,color=light,lw=.75,zorder=1)
        ax.add_patch(Rectangle((xx-1.48,y-.24),2.96,.48,color=sky,lw=0,zorder=2))
        ax.scatter((day.year-2020)*12+day.month,y,color=blue,edgecolor='white',s=30,zorder=3,lw=.7)
    f.add_artist(Rectangle((.304,.395),.039,.028,transform=f.transFigure,color=sky,lw=0))
    f.text(.354,.409,'Expected quarter',va='center',size=7.2)
    f.add_artist(plt.Line2D([.61],[.409],transform=f.transFigure,marker='o',ms=4.5,color=blue))
    f.text(.627,.409,'Handover month',va='center',size=7.2)
    label(f,.015,.311,'b','Potential reduction in waiting across five GasLog programmes')
    s=R('nomination8_checks').query("scope=='all'").iloc[0]
    ax=f.add_axes([.30,.073,.54,.177]);ax.set_axis_off();ax.set_xlim(0,2.7);ax.set_ylim(-.5,1.5)
    for y,key,name,col in [(1,'uniform_pool','Any ship in group',blue),(0,'uniform_same','Same customer only',rust)]:
        f.text(.05,.073+.177*(y+.5)/2,name,va='center',size=7.5)
        ax.barh(y,s[key],color=col,height=.46)
        f.text(.872,.073+.177*(y+.5)/2,f'{s[key]:.3f} mo',va='center',weight='bold',size=7.5)
    export(f,2)

def fig4():
    f=canvas(93)
    z=R('robust8_events')
    for i,(cohort,scope,desc) in enumerate([('panel','all','Main sample'),('panel','exclusions','Joint exclusion'),('earlier','all','Earlier IGU'),('trade','all','Trade register')]):
        q=z.query('cohort==@cohort and design==@scope').sort_values('review')
        assert len(q)==6
        x=.078+i*.234
        label(f,x-.014,.929,'abcd'[i],desc)
        f.text(x+.02,.845,str(q.groups.iloc[0])+' programmes',size=7.2,color=grey)
        ax=f.add_axes([x,.239,.193,.54])
        ax.set_ylim(-.42,8.35);ax.set_xlim(.7,6.3)
        ax.fill_between(q.review,q.lo,q.hi,facecolor=sky,alpha=.72,edgecolor='none')
        ax.plot(q.review,q['mean'],color=rust,lw=1.1,marker='s',ms=3,mec='white',mew=.36,ls=(0,(3,1.7)))
        ax.plot(q.review,q['empty'],color=blue,lw=1.4,marker='o',ms=4.55,mec='white',mew=.5)
        ax.set_xticks([1,2,3,4,5,6],['Jan','Feb','Mar','Apr','May','Jun']);ax.set_yticks(range(0,9,2))
        if i==0:ax.set_ylabel('Programmes awaiting a first ship',size=7.3,labelpad=5)
        else:ax.set_yticklabels([])
    for x,col,mark,ls,lab in [(.139,blue,'o','-','Observed count'),(.386,rust,'s','--','Reference mean')]:
        f.add_artist(plt.Line2D([x-.02,x,x+.02],[.068]*3,transform=f.transFigure,marker=mark,markevery=[1],ms=4.2,ls=ls,color=col))
        f.text(x+.033,.068,lab,va='center',size=7.3)
    f.add_artist(Rectangle((.613,.05),.038,.036,transform=f.transFigure,color=sky,lw=0))
    f.text(.664,.068,'Central 95% reference range',va='center',size=7.3)
    export(f,5)
def fig3():
    f=canvas(94)
    label(f,.015,.944,'a','Cover saved on two commitments')
    label(f,.535,.944,'b','Gap between the first two arrivals')
    a=f.add_axes([.092,.235,.355,.60])
    b=f.add_axes([.61,.235,.357,.60])
    v=R('exercise9_summary').query("sample=='panel3' and q==2").sort_values('h')
    u=R('exercise9_groups').query("cohort=='panel' and n>=3 and q==2 and cost==0")
    assert len(u)==37 and len(v)==7
    a.fill_between(v.h,v.joint,v.standalone,color='#DFEBEF',zorder=1)
    for k,color,marker,ls in [('standalone',rust,'s','--'),('joint',blue,'o','-')]:
        a.plot(v.h,v[k],marker=marker,ms=4.8,mec='white',mew=.55,color=color,lw=1.35,ls=ls,zorder=3)
    a.set_xlim(-.18,6.18);a.set_ylim(0,8.35);a.set_xticks(range(7));a.set_yticks(range(0,9,2))
    a.set_xlabel('Cost per change (months of cover)',labelpad=5)
    a.set_ylabel('Mean net saving (ship months)',labelpad=6)
    b.set_xlabel('Months between handovers',labelpad=5);b.set_ylabel('Programmes',labelpad=6)
    b.set_xticks(range(0,13,2));b.set_yticks(range(0,13,3))
    b.set_xlim(-.7,12.7);b.set_ylim(0,12.4)
    freq=u.excess.round().astype(int).value_counts().sort_index()
    b.bar(freq.index,freq,width=.73,color=blue,zorder=3)
    for ax in (a,b):
        ax.set_axisbelow(True);ax.grid(axis='y',color=light,lw=.48,linestyle='-')
    for x,col,mark,ls,lab in [(.082,rust,'s','--','Separate'),(.267,blue,'o','-','Joint')]:
        f.add_artist(plt.Line2D([x-.02,x,x+.02],[.046]*3,transform=f.transFigure,marker=mark,markevery=[1],ms=4.2,ls=ls,color=col))
        f.text(x+.032,.046,lab,va='center',size=7.4)
    f.text(.606,.046,'37 programmes   ·   140 vessels',va='center',size=7.4,color=grey)
    export(f,3)
def fig_access():
    f=canvas(102)
    label(f,.018,.944,'a','Gain from opening the customer pool')
    label(f,.536,.944,'b','Two Cheniere commitments')
    ax=f.add_axes([.174,.236,.290,.570])
    data=R('access10_summary').query("source=='issuer'")
    names=[('NYK',2018),('GasLog',2020),('Knutsen',2023),('Capital',2021),('Capital',2024)]
    ls=[]
    for i,(name,year) in enumerate(names):
        y=len(names)-1-i
        z=data[(data.issuer==name)&(data.target==year)].set_index('rule')
        a=z.loc['all','gain'];b=z.loc['at_least','gain'];c=z.loc['equal','gain']
        ax.plot([c,a],[y]*2,c=light,lw=2.2,zorder=1)
        for t,off,col,m in [(a,.17,grey,'s'),(b,0,blue,'o'),(c,-.17,rust,'^')]:
            ax.plot(t,y+off,marker=m,linestyle='None',color=col,ms=4.0)
        ls.append(name+' '+str(year))
    ax.set_xticks(range(0,11,2));ax.set_xlim(-.48,10.48);ax.set_ylim(-.48,4.48)
    ax.set_yticks(range(5),ls[::-1]);ax.tick_params(axis='y',length=0,pad=5)
    ax.set_axisbelow(True);ax.grid(axis='x',lw=.48,color=light)
    ax.set_xlabel('Mean gain (ship months)',labelpad=5)
    ax.spines.left.set_visible(False)
    for x,col,mark,lab in [(.031,grey,'s','Any size'),(.166,blue,'o','At least as large'),(.367,rust,'^','Equal size')]:
        f.add_artist(plt.Line2D([x],[.055],transform=f.transFigure,marker=mark,ms=4.2,ls='None',color=col))
        f.text(x+.016,.055,lab,va='center',size=7.1)
    d=R('day_checks')
    rec=d.query('year==2021 and joint_only==1').iloc[0]
    assert rec.first==9884021 and rec.second==9862918
    q=d.query('year==2021 and first==9862920').iloc[0]
    assert (pd.Timestamp(rec.first_date)-pd.Timestamp(q.first_date)).days==rec.joint_days
    f.text(.548,.820,'Capital Gas, 2021',size=8.1,weight='bold')
    f.text(.548,.751,'All four vessels had 174,000 m³ of capacity.',size=7.4)
    for y,imo,name,client in [(.624,9862918,'Aristarchos','Cheniere'),(.518,9862920,'Attalos','BP'),(.412,9879698,'Adamastos','Engie'),(.306,9884021,'Asklipios','Cheniere')]:
        times=d[(d['first']==imo)|(d['second']==imo)]
        x=times.iloc[0];date=pd.Timestamp(x.first_date if x['first']==imo else x.second_date)
        c=blue if client=='Cheniere' else rust if client=='BP' else grey
        f.add_artist(plt.Line2D([.552,.965],[y+.051]*2,transform=f.transFigure,color=light,lw=.6))
        f.text(.554,y,date.strftime('%d %b'),va='center',size=7.6,weight='bold',color=c)
        f.text(.674,y,name,va='center',size=7.6)
        f.text(.958,y,client,va='center',ha='right',size=7.6,color=c)
    f.add_artist(plt.Line2D([.552,.965],[.250]*2,transform=f.transFigure,color=light,lw=.6))
    for x,num,txt in [(.555,rec.separate_days,'Separate'),(.773,rec.joint_days,'Joint')]:
        f.text(x,.144,str(num)+' days',va='center',weight='bold',color=ink,size=10.4)
        f.text(x,.061,txt,va='center',size=7.4,color=grey)
    export(f,4)
if __name__=='__main__':fig1();fig2();fig3();fig_access();fig4()

