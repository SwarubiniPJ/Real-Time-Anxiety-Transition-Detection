"""Generate supplementary figures S1 and S2 from the checked-in v7 CSVs."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

root=Path(__file__).resolve().parents[1]
source=root/'supplementary_data'/'v7_outputs'
dest=root/'results'/'supplementary_figures'
dest.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                     'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})

assignments=pd.read_csv(source/'Table_S8e_clip_label_randomisation.csv')
labels=assignments['positive_clips'].astype(str)
observed=assignments.loc[labels=='1-3-5-7','mean_subject_clip_auc']
assert len(assignments)==70 and len(observed)==1
obs=float(observed.iloc[0]); values=assignments['mean_subject_clip_auc'].to_numpy(float)
matches=int(np.sum(values>=obs)); assert matches==10
fig,ax=plt.subplots(figsize=(6,3.8),layout='constrained')
ax.hist(values,bins=np.linspace(.25,.75,21),color='#4b9290',edgecolor='white')
ax.axvline(obs,color='#b53636',linewidth=2,label=f'Protocol AUC = {obs:.3f}')
ax.set(xlabel='Mean participant-specific clip AUC',ylabel='Number of assignments',
       title='Balanced clip-label assignments')
ax.text(.04,.95,f'{matches} of 70 assignments ≥ observed\nExact enumeration probability = {matches/70:.3f}',
        transform=ax.transAxes,va='top',fontsize=9,bbox={'facecolor':'white','edgecolor':'none','alpha':.85})
ax.legend(frameon=False,loc='upper right')
fig.savefig(dest/'Supplementary_Figure_S1_v7.png',dpi=600,facecolor='white')
fig.savefig(dest/'Supplementary_Figure_S1_v7.pdf',facecolor='white');plt.close(fig)

controls=pd.read_csv(source/'Table_S9c_transition_controls.csv')
fig,axes=plt.subplots(1,2,figsize=(9.2,3.8),sharex=True,sharey=True,layout='constrained')
for ax,(direction,filename,title,color,panel) in zip(axes,[
 ('NA->A','Table_S9_NA-toA_circular_null.csv','NA → A','#16877f','a'),
 ('A->NA','Table_S9_A-toNA_circular_null.csv','A → NA','#cf7838','b')]):
    x=pd.read_csv(source/filename)['null_auc'].to_numpy(float)
    row=controls[(controls.direction==direction)&(controls.control=='physiology_circular_test')].iloc[0]
    observed=float(row.roc_auc); actual=(int(np.sum(x>=observed))+1)/(len(x)+1)
    assert len(x)==1000 and np.isfinite(x).all() and abs(actual-float(row.permutation_p))<1e-12
    bins=np.linspace(.25,.70,37)
    if x.min()<bins[0] or x.max()>bins[-1]: raise ValueError('Histogram bins exclude data')
    ax.hist(x,bins=bins,color=color,alpha=.8,edgecolor='white',linewidth=.45)
    ax.axvline(.5,color='#6a6a6a',linestyle='--',linewidth=1.4)
    ax.axvline(observed,color='#b53636',linewidth=2)
    ax.set_title(title,fontsize=11,weight='bold',pad=8)
    ax.text(-.12,1.08,panel,transform=ax.transAxes,weight='bold',fontsize=13)
    ax.text(.03,.96,f'Observed AUC = {observed:.3f}\nMonte Carlo $P$ = {actual:.3f}',
            transform=ax.transAxes,ha='left',va='top',fontsize=9,
            bbox={'facecolor':'white','edgecolor':'none','alpha':.86,'pad':3})
    ax.set_xlim(.25,.70); ax.set_xlabel('Pooled held-out ROC AUC')
axes[0].set_ylabel('Number of circular shifts')
fig.legend(handles=[Line2D([0],[0],color='#b53636',lw=2,label='Observed AUC'),
                    Line2D([0],[0],color='#6a6a6a',lw=1.4,ls='--',label='AUC = 0.5')],
           loc='outside lower center',ncol=2,frameon=False,fontsize=9)
fig.savefig(dest/'Supplementary_Figure_S2_v7.png',dpi=600,facecolor='white')
fig.savefig(dest/'Supplementary_Figure_S2_v7.pdf',facecolor='white');plt.close(fig)
print('Supplementary figures regenerated from v7 CSV files:',dest)
