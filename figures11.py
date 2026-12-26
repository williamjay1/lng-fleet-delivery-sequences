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
    stem='Figure_'+str(i)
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
    if os.getenv('PREVIEW'):f.savefig(stem+'_proof.png',dpi=145)
    if not os.getenv('FAST_ONLY'):f.savefig(stem+'.png',dpi=1200)
    plt.close(f)


def clean(a):
    a.set_axisbelow(True)
    a.grid(axis='y',color=light,lw=.5)
    a.xaxis.labelpad=5
    a.yaxis.labelpad=5

def one():
    f=canvas(89)
    label(f,.018,.94,'a','One order book, five delivery paths')
    label(f,.54,.94,'b','Groups complete by December')
    z=R('profile11_groups').query("sample=='panel' and target==2021 and builder=='Hyundai'").sort_values('first')
    a=f.add_axes([.171,.21,.328,.6])
    a.set(xlim=(.5,12.5),ylim=(-.55,4.55),xticks=[1,3,6,9,12],xlabel='Delivery month in 2021')
    a.set_yticks(range(5),['Flex LNG','TMS Cardiff','Consolidated','Capital Gas','NYK'])
    for j,g in enumerate(z.itertuples()):
        t=np.array(sorted(map(int,g.months.split())))
        color=rust if g.owner=='capital gas' else blue
        a.plot([1,12],[j,j],color=light,lw=.65)
        a.plot(t,[j]*len(t),color=color,lw=1.6)
        for k in set(t):
            for y in np.arange(sum(t==k))*.29-(sum(t==k)-1)*.145:
                a.plot(k,j+y,'o',color=color,mec='white',mew=.65,ms=5.8)
    a.spines['left'].set_visible(False);a.tick_params(axis='y',left=False)
    b=f.add_axes([.628,.21,.34,.6]);clean(b)
    v=R('profile11_all').query('met==1').span.value_counts().reindex(range(12),fill_value=0)
    b.bar(v.index,v,width=.77,color=[blue if j<6 else rust for j in v.index])
    b.set(xlim=(-.6,11.6),ylim=(0,15),yticks=[0,3,6,9,12,15],xticks=range(12),xlabel='Months with partial delivery',ylabel='Number of groups')
    export(f,1)

def two():
    f=canvas(91)
    label(f,.018,.94,'a','Common share of each group')
    label(f,.533,.94,'b','Common number of vessels')
    z=R('value11_curve').query("sample=='panel'")
    a=f.add_axes([.112,.2,.349,.596]);clean(a)
    q=z[z.scale=='share']
    w=R('envelope11').query("variant=='annual_miss_and_alternatives' and estimand=='cumulative'")
    x=np.r_[0,q.cap*100,100]
    a.fill_between(x,np.r_[0,w.minimum,0],np.r_[0,w.maximum,0],color=sky,alpha=.95)
    a.plot(x,np.r_[0,q.gap,0],'-o',c=blue,lw=1.25,ms=2.9,mec='white',mew=.35)
    a.set(ylim=(0,.32),xlim=(0,100),yticks=[0,.08,.16,.24,.32],xticks=[0,25,50,75,100],xlabel='Cap on delivered share (%)',ylabel='Gap per scheduled ship (months)')
    a.text(50,.289,'Half of each group',ha='center',va='center',color=blue,weight='bold')
    b=f.add_axes([.634,.2,.342,.596]);clean(b)
    c=z[z.scale=='count']
    b.bar(c.cap,c.gap,color=[blue]+[rust]*7,width=.7)
    b.axhline(0,color=ink,lw=.55)
    b.set(ylim=(-.09,.235),yticks=[-.05,0,.05,.1,.15,.2],xticks=range(1,9),xlabel='Cap on delivered vessels',ylabel='Gap per group (ship months)')
    export(f,2)

def three():
    f=canvas(83)
    z=R('profile11_curve').query("sample=='panel'")
    for j,(s,t) in enumerate([('none','Awaiting first ship'),('partial','Partly delivered'),('full','Complete')]):
        label(f,[.015,.355,.681][j],.935,'abc'[j],t)
        a=f.add_axes([.096+.309*j,.218,.255,.534]);clean(a)
        a.axvline(12,c='#84959F',lw=.7,ls=':',zorder=0)
        a.plot(z.month,z['ref_'+s],ls=(0,(3,1.8)),color=rust,lw=1.3)
        a.plot(z.month,z[s],'-o',color=blue,ms=3.1,mec='white',mew=.45,lw=1.1)
        a.set(xlim=(-.4,17.4),ylim=(0,84),yticks=[0,20,40,60,80],xticks=[0,3,6,9,12,15,17],xlabel='Months elapsed')
        if j==0:a.set_ylabel('Number of groups')
    for x,col,l,ls in [(.311,blue,'Recorded','-'),(.513,rust,'Reallocation mean','--')]:
        f.add_artist(plt.Line2D([x,x+.045],[.834]*2,transform=f.transFigure,color=col,lw=1.45,ls=ls))
        f.text(x+.055,.834,l,va='center',size=7.6)
    export(f,3)

def four():
    f=canvas(101)
    label(f,.019,.942,'a','Dispersion of delivered shares')
    label(f,.568,.942,'b','Months of partial delivery')
    z=R('value11_results').set_index('sample')
    d=R('profile11_results').set_index('sample')
    a=f.add_axes([.213,.185,.266,.615]);b=f.add_axes([.654,.185,.317,.615])
    keys=['panel','first_period','late_period','no_Samsung','known','capacity','rotation','earlier','trade']
    ticks=['Main panel','2018 to 2022','2023 to 2025','Omit Samsung','Dated vessels','Same capacity','Rotate roster','Earlier IGU','Trade register']
    for ax in [a,b]:
        ax.set_ylim(-.6,len(ticks)-.4)
        ax.set_yticks(range(len(ticks)),ticks[::-1] if ax is a else [])
        ax.tick_params(axis='y',left=False)
        ax.spines['left'].set_visible(False)
        ax.axhline(1.5,color=grey,lw=.5,ls=':')
        ax.xaxis.labelpad=6
    a.axvline(0,color=grey,lw=.7)
    a.set(xlim=(-.19,.25),xticks=[-.15,-.05,.05,.15,.25],xlabel='Area between share curves (months)')
    b.set(xlim=(0,12.5),xticks=[0,3,6,9,12],xlabel='Mean duration (months)')
    for j,k in enumerate(keys[::-1]):
        u=z.loc[k];v=d.loc[k]
        for ax,x,lo,hi in [(a,u.area,u.lower,u.upper),(b,v.partial,v.lo_partial,v.hi_partial)]:
            ax.plot([lo,hi],[j,j],c='#A8BBC4',lw=3.8,solid_capstyle='butt')
            ax.plot(x,j,marker='o',ms=5.5,color=blue if j>1 else rust,mew=.6,mec='white')
        b.text(-.5,j,ticks[::-1][j],ha='right',va='center',size=7.3)
    f.add_artist(plt.Line2D([.223,.264],[.857,.857],transform=f.transFigure,color='#A8BBC4',lw=4))
    f.text(.28,.857,'Central 95% of reallocations',size=7.4,va='center')
    for x,col,l in [(.614,blue,'Panel'),(.762,rust,'Historical lists')]:
        f.add_artist(plt.Line2D([x],[.857],transform=f.transFigure,color=col,ms=5,marker='o'))
        f.text(x+.017,.857,l,size=7.4,va='center')
    export(f,4)

def five():
    f=canvas(88)
    label(f,.018,.936,'a','Allowing for the printed sequence')
    label(f,.549,.936,'b','Matching the gap in numbers')
    z=R('spacing11_summary').query("sample=='panel'")
    for j,(x,lab,ticks) in enumerate([
         (.196,[('base','all'),('roster_exact','all'),('number_band','all'),('number_exact','all')],['Basic match','Row distance','Number band','Exact distance']),
         (.723,[('number_exact',s) for s in ['all','dates_known','omit_2022','2023_25']],['All dates','Known dates','Omit 2022','2023 to 2025'])]):
        a=f.add_axes([x,.212,.244,.588])
        a.set(xlim=(-2.2,5.6),ylim=(-.57,3.57),xticks=[-2,0,2,4],xlabel='Difference (months)')
        a.set_yticks(range(4),ticks[::-1])
        a.tick_params(axis='y',left=False)
        a.spines['left'].set_visible(False)
        a.axvline(0,color=grey,lw=.8,ls='--')
        for k,(key,s) in enumerate(lab[::-1]):
            u=z.query('design==@key and subset==@s').iloc[0]
            a.plot([u.lower,u.upper],[k,k],lw=1.15,c=blue)
            a.plot(u.difference,k,marker='o',color=blue if j==0 else rust,ms=5.8,mec='white',mew=.6)
    export(f,5)
if __name__=='__main__':
    one();two();three();four();five()
