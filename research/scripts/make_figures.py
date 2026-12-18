# Copyright 2026 Yusha Ali
# SPDX-License-Identifier: Apache-2.0
"""Regenerate all manuscript figures from the saved aggregate tables in ../data."""
import json, pathlib, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
R = pathlib.Path(__file__).resolve().parent.parent
D, F = R/'data', R/'figures'
plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],'mathtext.fontset':'dejavuserif',
 'font.size':8.5,'axes.titlesize':9,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'pdf.fonttype':42})
BLUE,ORANGE,GREEN,RED,GREY='#2b5c8a','#d98c1f','#2e7d52','#a63d32','#8a9199'
def save(fig,name):
    fig.savefig(F/f'{name}.pdf',bbox_inches='tight'); fig.savefig(F/f'{name}.png',dpi=220,bbox_inches='tight'); plt.close(fig)

# 1. checkpoint x task matrix
b=pd.read_csv(D/'S1_matched_benchmarks_all_checkpoints.csv'); w=pd.read_csv(D/'S2_wikitext_bpb.csv')
order=['early_pretrain','colab_pretrain','base','pretrain_last','s512_first','s512_late','foundation_lora','signed_quantity',
 'fcl01_arm_a','fcl01_arm_b_cpt','fcl01_arm_b_final','fcl02_sft64','fcl03_rolling_7750','fcl04_a240','fcl04_a400','s075','final']
tasks=[('sciq','SciQ'),('boolq','BoolQ'),('piqa','PIQA'),('blimp','BLiMP'),('arc_easy','ARC\nEasy'),('arc_challenge','ARC\nChall.'),
 ('lambada','LAM-\nBADA'),('mmlu','MMLU'),('truthfulqa_mc','TQA\nMC'),('winogrande','Wino-\nGrande'),('gsm8k','GSM\n8K')]
acc=b.pivot(index='checkpoint',columns='benchmark',values='accuracy_pct').loc[order]
dif=b.pivot(index='checkpoint',columns='benchmark',values='diff_vs_final_pp').loc[order]
p=b.pivot(index='checkpoint',columns='benchmark',values='p_holm').loc[order]
ws=w.set_index('checkpoint').loc[order]
fig,(a1,a2)=plt.subplots(1,2,figsize=(8.2,5.2),gridspec_kw={'width_ratios':[11,1.25],'wspace':.04})
M=dif[[t for t,_ in tasks]].values
a1.imshow(M,cmap='RdBu',norm=TwoSlopeNorm(0,-18,18),aspect='auto')
for i,c in enumerate(order):
    for j,(t,_) in enumerate(tasks):
        star='*' if (c!='final' and p.loc[c,t]<.05) else ''
        a1.text(j,i,f'{acc.loc[c,t]:.1f}{star}',ha='center',va='center',fontsize=6.5,color='white' if abs(M[i,j])>10 else 'black',
                fontweight='bold' if star else 'normal')
a1.set_xticks(range(11),[n for _,n in tasks],fontsize=7.4); a1.xaxis.tick_top(); a1.set_yticks(range(17),order,family='DejaVu Sans Mono',fontsize=6.8)
bp=ws.byte_weighted_bpb.values; dd=bp-ws.loc['final','byte_weighted_bpb']
a2.imshow(-dd[:,None],cmap='RdBu',norm=TwoSlopeNorm(0,-.25,.25),aspect='auto')
for i,c in enumerate(order):
    star='*' if (c!='final' and ws.p_holm.iloc[i]<.05) else ''
    a2.text(0,i,f'{bp[i]:.3f}{star}',ha='center',va='center',fontsize=6.6,color='white' if abs(dd[i])>.17 else 'black',fontweight='bold' if star else 'normal')
a2.set_xticks([0],['WikiText\nBPB ↓']); a2.xaxis.tick_top(); a2.set_yticks([])
for a in (a1,a2):
    a.tick_params(length=0); [s.set_visible(False) for s in a.spines.values()]; a.axhline(15.5,color='black',lw=1)
fig.subplots_adjust(top=.86); save(fig,'fig1_checkpoints')

# 2. context
q=pd.read_csv(D/'S5_context_cells.csv'); L=[128,512,1024,1800]
fx=[('clean','Clean',GREEN),('near_miss','Near-miss',ORANGE),('missing','Missing',RED),('conflict','Conflict','#5e1f1a')]
fig,ax=plt.subplots(1,3,figsize=(8.0,2.85),gridspec_kw={'width_ratios':[1.35,1,1],'wspace':.42})
main=q[q.category=='context']
for k,lab,col in fx:
    ax[0].plot(range(4),[main[(main.fixture==k)&(main.length==l)].margin_mean.mean() for l in L],marker='o',color=col,label=lab,ms=3.5)
ax[0].plot(range(4),[main[main.length==l].margin_mean.mean() for l in L],'k--',lw=1,marker='s',ms=3,label='Pooled')
ax[0].axhline(0,color=GREY,lw=.7); ax[0].set_xticks(range(4),L); ax[0].set_xlabel('Context length (tokens)')
ax[0].set_ylabel('Margin $m$ (nats/token)'); ax[0].set_ylim(-7.4,4.3); ax[0].legend(ncol=2,fontsize=6.6,loc='upper left',columnspacing=.8,handlelength=1.5); ax[0].set_title('(a) Margin by fixture')
for n,(hi,lo,title) in enumerate([('clean','near_miss','(b) Clean − near-miss'),('missing','conflict','(c) Missing − conflict')],1):
    for off,cat,col,lab in [(-.18,'context',BLUE,'Main (4 per cell)'),(.18,'context_extension',GREY,'Extension (12 per cell)')]:
        t=q[q.category==cat].pivot_table(index=['family','length','position'],columns='fixture',values='margin_mean'); d=t[hi]-t[lo]
        for f in range(3):
            v=d.xs(f,level='family').values
            ax[n].scatter(f+off+np.linspace(-.08,.08,len(v)),v,s=7,color=col,alpha=.65,lw=0,label=lab if f==0 else None)
            ax[n].hlines(v.mean(),f+off-.13,f+off+.13,color='black',lw=1.4)
    ax[n].axhline(0,color=GREY,lw=.7); ax[n].set_xticks(range(3),['Numeric','Color','Direction'],fontsize=6.7); ax[n].set_title(title)
ax[1].set_ylabel('Difference in margin'); ax[1].set_ylim(min(-1.2,ax[1].get_ylim()[0]),max(8,ax[1].get_ylim()[1])); ax[2].set_ylim(min(-1.2,ax[2].get_ylim()[0]),max(8,ax[2].get_ylim()[1])); ax[1].legend(fontsize=6.2,loc='upper right',handletextpad=.1)
save(fig,'fig2_context')

# 3. heads and components
h=pd.read_csv(D/'S3_head_effects_160heads.csv'); h['w']=h['mean']*h.n
eff={}
for op,g in h.groupby('operation'):
    a=g.groupby(['layer','head'])[['w','n']].sum(); eff[op]=a.w/a.n
G=eff['head_zero'].unstack().values
fig=plt.figure(figsize=(8.3,3.25)); gs=fig.add_gridspec(1,3,width_ratios=[1.0,.94,1.10],wspace=.83)
a=fig.add_subplot(gs[0]); im=a.imshow(G,cmap='RdBu_r',norm=TwoSlopeNorm(0,-.4,1.2),aspect='auto')
a.set_xlabel('Head'); a.set_ylabel('Block'); a.set_xticks(range(0,10,3)); a.set_yticks(range(0,16,3)); a.set_title('(a) All 160 heads, zeroed')
fig.colorbar(im,ax=a,fraction=.06,pad=.03).ax.tick_params(labelsize=6.5)
a=fig.add_subplot(gs[1]); top=eff['head_zero'].sort_values(ascending=False).head(8); y=np.arange(8)
a.barh(y-.2,top.values,.38,color=BLUE,label='Zero'); a.barh(y+.2,[eff['head_mean'][i] for i in top.index],.38,color=GREY,label='Mean')
a.set_yticks(y,[f'L{l}H{k}' for l,k in top.index]); a.invert_yaxis(); a.set_xlabel('ΔNLL (nats/token)'); a.legend(fontsize=7); a.set_title('(b) Largest effects')
c=pd.read_csv(D/'S4_components_pairs_patching_induction.csv')
a=fig.add_subplot(gs[2])
for op,lab,col in [('block','Block bypass',BLUE),('attention','Attention removed',ORANGE),('mlp','MLP removed',GREEN)]:
    z=c[(c.category=='components')&(c.operation==op)].sort_values('layer')
    a.plot(z.layer,z['mean'],marker='o',ms=2.8,color=col,label=lab)
    a.fill_between(z.layer.to_numpy(),z.ci_lo.to_numpy(),z.ci_hi.to_numpy(),color=col,alpha=.18,lw=0)
a.axhline(0,color=GREY,lw=.7); a.set_xlabel('Block'); a.set_ylabel('ΔNLL (nats/token)'); a.legend(fontsize=6.6); a.set_title('(c) Sublayers and blocks')
save(fig,'fig3_heads')

# 4. patching
fig,ax=plt.subplots(1,2,figsize=(7.2,2.65),gridspec_kw={'width_ratios':[1,1.25],'wspace':.3})
z=c[c.category=='activation_patching'].sort_values('layer')
ax[0].errorbar(z.layer[:15],z['mean'][:15],yerr=[(z['mean']-z.ci_lo)[:15],(z.ci_hi-z['mean'])[:15]],fmt='o-',color=BLUE,ms=3.5,capsize=2,lw=1)
r=z.iloc[15]; ax[0].errorbar([15],[r['mean']],yerr=[[r['mean']-r.ci_lo],[r.ci_hi-r['mean']]],fmt='D',mfc='white',color=RED,capsize=2)
ax[0].annotate('Final block: direct input\nto final norm and head',(14.8,r['mean']),(4.2,1.15),fontsize=7,arrowprops={'arrowstyle':'->','lw':.7})
ax[0].set_xlabel('Patched block'); ax[0].set_ylabel('Rescue (nats, sequence NLL)'); ax[0].set_title('(a) Last-position residual patching')
heads=[(14,0),(14,3),(13,0),(14,6),(13,8)]
ind=c[c.category.str.startswith('induction')]
rnd=ind[(ind.category=='induction_repeated_pattern')&(ind.operation=='random')]['mean']
ax[1].axhspan(rnd.min(),rnd.max(),color='#cfd5da',label='Random-head means (repeated)')
for off,cat,col,lab in [(-.2,'induction_repeated_pattern',BLUE,'Repeated pattern'),(.2,'induction_copy',GREY,'Copy')]:
    s=ind[(ind.category==cat)&(ind.operation=='selected')].set_index(['layer','head']).loc[heads]
    ax[1].bar(np.arange(5)+off,s['mean'],.38,color=col,label=lab,yerr=[s['mean']-s.ci_lo,s.ci_hi-s['mean']],capsize=2,error_kw={'lw':.8})
ax[1].set_xticks(range(5),[f'L{l}H{k}'+('\n(n=48)' if (l,k)==(14,6) else '\n(n=96)') for l,k in heads]); ax[1].axhline(0,color='black',lw=.6)
ax[1].set_ylabel('Target NLL restored (nats)'); ax[1].legend(fontsize=6.8); ax[1].set_title('(b) Selected-head patching')
save(fig,'fig4_patching')

# 5. representations and drift
s8=pd.DataFrame(json.load(open(D/'S8_representation_summary.json')))
s9=pd.DataFrame(json.load(open(D/'S9_spectra_and_drift_summary.json'))['component_drift'])
sel=[('final','final',BLUE),('foundation_lora','foundation_lora',GREEN),('signed_quantity','signed_quantity',ORANGE),('fcl01_arm_b_cpt','fcl01_arm_b_cpt',RED)]
fig,ax=plt.subplots(1,2,figsize=(7.6,2.65),gridspec_kw={'wspace':.3})
groups=['embedding','attention','mlp','normalization','output']
for i,(m,lab,col) in enumerate(sel):
    z=s8[s8.model==m].sort_values('layer'); ax[0].plot(z.layer,z.mean_cka,color=col,label=lab,marker='o',ms=2.5)
    d=s9[s9.model==m].set_index('component').loc[groups].relative_parameter_norm*100
    ax[1].bar(np.arange(5)+(i-1.5)*.2,d,.2,color=col,label=lab)
ax[0].set_xlabel('Block'); ax[0].set_ylabel('Linear CKA to base'); ax[0].legend(fontsize=6.8); ax[0].set_title('(a) Representation similarity (8 panels)')
ax[1].set_xticks(range(5),['Embed.','Attn.','MLP','Norm','Output'],fontsize=7.5); ax[1].set_ylabel('Relative norm change vs base (%)'); ax[1].set_title('(b) Parameter drift by group')
save(fig,'fig5_representations')
