# Copyright 2026 Yusha Ali
# SPDX-License-Identifier: Apache-2.0
"""Write LaTeX table fragments for the supplement from the saved aggregates."""
import json, pathlib, pandas as pd, numpy as np
R=pathlib.Path(__file__).resolve().parent.parent; D,T=R/'data',R/'tables'
tt=lambda s:r'\texttt{'+s.replace('_',r'\_')+'}'
def table(name,cols,head,rows,caption):
    body='\n'.join(' & '.join(map(str,r))+r'\\' for r in rows)
    (T/f'{name}.tex').write_text(f"\\begin{{longtable}}{{{cols}}}\n\\caption{{{caption}}}\\\\\\toprule\n{head}\\\\\\midrule\\endfirsthead\n\\toprule\n{head}\\\\\\midrule\\endhead\n\\bottomrule\\endfoot\n{body}\n\\end{{longtable}}\n")
f=lambda x,d=2:f'${x:+.{d}f}$'
b=pd.read_csv(D/'S1_matched_benchmarks_all_checkpoints.csv')
s=b[(b.checkpoint!='final')&(b.p_holm<.05)].sort_values(['benchmark','diff_vs_final_pp'],ascending=[True,False])
table('sig','llrrrr','Task & Checkpoint & Paired $n$ & Diff. (pp) & 95\\% CI & Holm $p$',
 [[r.benchmark.replace('_',' '),tt(r.checkpoint),r.paired_n,f(r.diff_vs_final_pp),f'[{r.ci_lo_pp:+.2f}, {r.ci_hi_pp:+.2f}]',f'{r.p_holm:.4f}'] for r in s.itertuples()],
 'All Holm-significant matched comparisons; difference is checkpoint minus \\texttt{final}.')
w=pd.read_csv(D/'S2_wikitext_bpb.csv').sort_values('byte_weighted_bpb')
table('wiki','lrrrr','Checkpoint & BPB & Mean doc. diff. & 95\\% CI & Holm $p$',
 [[tt(r.checkpoint),f'{r.byte_weighted_bpb:.4f}']+(['---']*3 if r.checkpoint=='final' else [f(r.mean_document_bpb_diff_vs_final,4),f'[{r.ci_lo:+.4f}, {r.ci_hi:+.4f}]',f'{r.p_holm:.4f}']) for r in w.itertuples()],
 'WikiText, 62 documents. BPB is byte-weighted; differences (checkpoint minus \\texttt{final}) are unweighted document means.')
h=pd.read_csv(D/'S3_head_effects_160heads.csv'); h['w']=h['mean']*h.n
e={op:g.groupby(['layer','head']).w.sum()/192 for op,g in h.groupby('operation')}
ext=h[(h.n==144)&(h.operation=='head_zero')].set_index(['layer','head'])
def hrows(ix): return [[f'L{l}H{k}',f(e['head_zero'][(l,k)],3),f(e['head_mean'][(l,k)],3),f(ext.loc[(l,k),'mean'],3),f"[{ext.loc[(l,k),'ci_lo']:+.3f}, {ext.loc[(l,k),'ci_hi']:+.3f}]"] for l,k in ix]
z=e['head_zero'].sort_values()
table('heads','lrrrr','Head & Zero (192) & Mean (192) & Zero (144) & 95\\% CI (144)',hrows(z.index[::-1][:12])+hrows(z.index[:8]),
 'Single-head effects, nats per target token.')
c=pd.read_csv(D/'S4_components_pairs_patching_induction.csv')
m=c[c.category=='components'].pivot(index='layer',columns='operation',values='mean')
table('comp','rrrrrr','Block & Attention & MLP & Bypass & Gate mean & Value mean',[[l]+[f(m.loc[l,o],3) for o in ['attention','mlp','block','gate_mean','value_mean']] for l in m.index],
 'Component effects, main 40-prompt set (nats per target token). ``Gate'' and ``value'' replace SwiGLU gate- or up-projection activations with calibration means.')
p=c[c.category=='activation_patching'].sort_values('layer')
table('patch','rrrr','Block & Rescue (nats) & 95\\% CI & Holm $p$',[[r.layer,f(r.mean,3),f'[{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]',f'{r.p_holm:.4f}'] for r in p.itertuples()],
 'Final-position residual patching, 32 pairs. Block 15 is the last Transformer block; see the main report.')
i=c[c.category.str.startswith('induction')].copy(); i['task']=i.category.str.replace('induction_','').str.replace('_',' ')
i=i.sort_values(['task','operation','mean'],ascending=[False,False,False])
table('ind','lllrrr','Task & Set & Head & $n$ & Restored (nats) & 95\\% CI',[[r.task,r.operation,f'L{r.layer}H{r.head}',r.n,f(r.mean,3),f'[{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]'] for r in i.itertuples()],
 'All induction-like head patching results.')
q=pd.read_csv(D/'S5_context_cells.csv'); rows=[]
for cat,lab in [('context','Main'),('context_extension','Ext.')]:
    g=q[q.category==cat]
    for fx in ['clean','near_miss','missing','conflict']:
        x=g[g.fixture==fx]; rows.append([lab,fx.replace('_','-')]+[f(x[x.family==k].margin_mean.mean()) for k in range(3)]+[f(x[x.position==k].margin_mean.mean()) for k in [.1,.5,.9]])
table('ctx','llrrrrrr','Set & Fixture & Numeric & Color & Direction & Pos. 0.1 & Pos. 0.5 & Pos. 0.9',rows,'Context margins by family and evidence position (nats per token; means of cell means).')
s8=pd.DataFrame(json.load(open(D/'S8_representation_summary.json'))).groupby('model').mean_cka.agg(['mean','min'])
d=pd.DataFrame(json.load(open(D/'S9_spectra_and_drift_summary.json'))['component_drift']).pivot(index='model',columns='component',values='relative_parameter_norm')*100
table('rep','lrrrrrrr','Checkpoint & CKA mean & CKA min & Embed. & Attn. & MLP & Norm & Output',
 [[tt(m),f'{s8.loc[m,"mean"]:.3f}',f'{s8.loc[m,"min"]:.3f}']+[f'{d.loc[m,k]:.2f}' for k in ['embedding','attention','mlp','normalization','output']] for m in s8.sort_values('mean').index if m!='base'],
 'Linear CKA to \\texttt{base} (mean and minimum over blocks) and relative parameter-norm change (\\%).')
