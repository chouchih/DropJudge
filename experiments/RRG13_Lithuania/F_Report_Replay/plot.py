from pathlib import Path
import csv,matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
root=Path(__file__).resolve().parent
rows=list(csv.DictReader((root/'04_tables/three_panels.csv').open(encoding='utf-8-sig')))
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10.4,'pdf.fonttype':42,'svg.fonttype':'none'})
fig,axs=plt.subplots(1,2,figsize=(9.2,3.02),sharey=True)
fig.subplots_adjust(left=.154,right=.97,top=.735,bottom=.26,wspace=.19)
for ax,st,xlim,xt,title,col in zip(axs,['positive','negative'],[(-2.4,1.1),(-1.1,1.1)],[[-2,-1,0,1],[-1,-.5,0,.5,1]],['A   Positive regions','B   Negative regions'],['#b5522d','#006b72']):
 data=[r for r in rows if r['state']==st]
 ax.set_xlim(xlim);ax.set_ylim(-.5,2.5);ax.set_xticks(xt)
 ax.axvline(0,ls='--',color='#7a8792',lw=1)
 ax.set_yticks([2,1,0],[a['dataset'] for a in data])
 ax.tick_params(axis='both',length=0,pad=6,labelcolor='#283f50')
 ax.spines[['top','right','left']].set_visible(False)
 ax.spines['bottom'].set_color('#bccbd1')
 for idx,a in enumerate(data):
  x,lo,hi=[float(a[v]) for v in ('delta_pp','lo','hi')];y=2-idx
  ax.errorbar(x,y,xerr=[[x-lo],[hi-x]],fmt='o',capsize=4,markersize=6.3,lw=1.7,capthick=1.4,color=col)
  ax.text(x,y+.175,f'{x:+.3f}',ha='center',va='bottom',fontsize=9.1,color=col,weight='bold')
 ax.set_title(title,loc='left',fontsize=12.3,color='#172f42',weight='bold',pad=23)
 ax.text(0,1.04,'Lower favors Risk' if st=='positive' else 'Higher favors Risk',transform=ax.transAxes,color='#576775',fontsize=9.7,ha='left',va='bottom')
fig.text(.56,.04,'PASS rate difference, Risk minus Score (percentage points)',ha='center',fontsize=10.4,color='#253c4d')
for extension in ('pdf','png','svg'):fig.savefig(root/('02_figures/Risk_vs_Score.'+extension),dpi=340,facecolor='white')
