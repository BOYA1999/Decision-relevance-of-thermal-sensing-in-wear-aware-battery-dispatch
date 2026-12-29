from pathlib import Path
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

here=Path(__file__).resolve().parent
d=pd.read_csv(here/'02_interval'/'decisions.csv')
s=d[d.hard & (d.seed==41) & (d['mode']=='full')].sort_values('shift_K')
assert len(s)==33
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':8,'axes.spines.top':True,'axes.spines.right':True,'axes.linewidth':.6,'axes.labelweight':'bold','xtick.direction':'out','ytick.direction':'out','pdf.fonttype':42})
fig,(a,b)=plt.subplots(2,1,figsize=(3.24,3.38),sharex=True)
fig.subplots_adjust(left=.17,right=.964,bottom=.14,top=.89,hspace=.28)
for ax,panel in [(a,'a'),(b,'b')]:
 ax.text(-.19,1.02,panel,weight='bold',size=10,transform=ax.transAxes)
 ax.tick_params(length=2.8,width=.65,pad=2)
 ax.axhline(0,lw=.6,color='#8BA2AB',ls='--')
 for k in [27,29]:ax.axvline(k,lw=.6,color='#B3BFC5',ls=(0,(2,3)))
for dt,c,m,ls in [(900,'#29486D','o','-'),(300,'#AC5228','s','--'),(150,'#087C75','^',':')]:
 g=s[s.dt_s==dt]
 opts=dict(color=c,marker=m,markersize=3.3,markerfacecolor='white',lw=1.12,ls=ls,markeredgewidth=.9)
 a.plot(g.shift_K,g.tj_min_K,label=f'{dt} s',**opts)
 b.plot(g.shift_K,g.delta_kW,**opts)
a.set(ylabel='Junction margin (K)',ylim=(-.55,11.3),yticks=[0,2,4,6,8,10])
b.set(ylabel='Full − mean (kW)',xlabel='Additional ambient shift (K)',ylim=(-.34,1.34),yticks=[-.2,0,.4,.8,1.2],xticks=[20,22,24,26,27,28,29,30],xlim=(19.6,30.4))
fig.legend(loc='upper center',ncol=3,frameon=False,columnspacing=1.5,handletextpad=.5)
for ext in ['png','pdf']:
 fig.savefig(here/('Figure6.'+ext),dpi=600)

