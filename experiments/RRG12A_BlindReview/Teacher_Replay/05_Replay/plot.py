"""Optional redraw. Requires Matplotlib. Writes to a new folder."""
from pathlib import Path
import csv,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
root=Path(__file__).resolve().parents[1]
data=list(csv.DictReader((root/'04_Data/paired.csv').open(encoding='utf-8-sig')))
out=Path(sys.argv[1]) if len(sys.argv)>1 else root/'redrawn'
out.mkdir(exist_ok=False)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'svg.fonttype':'none','axes.unicode_minus':True})
ink='#182E42';grey='#4B5F70'
fig=plt.figure(figsize=(8.35,4.35))
def fmt(x):
 return (f'{x:+.3f}'.replace('-','−') if x else '0.000')
for idx,(st,title,sub) in enumerate([('positive','A    Positive-region pass rate','Lower favors risk routing'),('negative','B    Negative-region pass rate','Higher favors risk routing')]):
 y=.558-idx*.456
 ax=fig.add_axes([.243,y,.402,.275]);fig.text(.02,y+.326,title,color=ink,weight='bold',fontsize=10.8)
 fig.text(.405,y+.326,sub,color=grey,fontsize=8.6)
 fig.text(.985,y+.326,'Difference [95% interval]',color=grey,fontsize=8.4,ha='right')
 if not idx:ax.set_xlim(-2.6,1.1);ax.set_xticks([-2.5,-2,-1.5,-1,-.5,0,.5,1])
 else:ax.set_xlim(-1.55,.85);ax.set_xticks([-1.5,-1,-.5,0,.5])
 ax.set_ylim(-.6,3.85);ax.set_yticks([]);ax.tick_params(axis='x',length=0,pad=3,labelsize=8,colors=grey)
 ax.spines[:].set_visible(False);ax.grid(axis='x',color='#DFE6EB',lw=.5);ax.axvline(0,color='#576978',lw=.85,linestyle='--')
 for i,ds in enumerate(('UAVDT','EVD4UAV')):
  col,marker=('#006C70','o') if i==0 else ('#A2490B','s')
  for j,comp in enumerate(('ORIGINAL','D1_SCORE_SV')):
   a,=[r for r in data if (r['dataset'],r['scope'],r['state'],r['comparator'])==(ds,'frozen',st,comp)]
   yy=3.25-2.3*i-.95*j
   v,l,h=[float(a[k]) for k in ['delta_pp','lo_pp','hi_pp']]
   ax.errorbar(v,yy,xerr=[[v-l],[h-v]],fmt=marker,color=col,ms=5,capsize=2.8,lw=1.5,zorder=3)
   tr=ax.get_yaxis_transform()
   ax.text(-.55,yy,ds if j==0 else '',ha='left',va='center',transform=tr,fontsize=8.2,weight='bold',color=col)
   ax.text(-.029,yy,('vs. original','vs. D1 score')[j],ha='right',va='center',transform=tr,fontsize=8.1,color=ink)
   ax.text(1.84,yy,f'{fmt(v)}    [{fmt(l)}, {fmt(h)}]',transform=tr,va='center',ha='right',fontsize=8.8,color=ink)
fig.text(.5,.016,'Risk routing minus comparator (percentage points)',ha='center',fontsize=9.5,color=ink)
for typ in ['pdf','svg','png']:
 fig.savefig(out/('Figure_matched_budgets.'+typ),dpi=500,facecolor='white')
