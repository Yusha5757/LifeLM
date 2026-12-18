# Copyright 2026 Yusha Ali
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import pandas as pd,json,hashlib
d=Path(__file__).resolve().parent.parent/'data'
b=pd.read_csv(d/'S1_matched_benchmarks_all_checkpoints.csv');w=pd.read_csv(d/'S2_wikitext_bpb.csv');h=pd.read_csv(d/'S3_head_effects_160heads.csv');c=pd.read_csv(d/'S4_components_pairs_patching_induction.csv');q=pd.read_csv(d/'S5_context_cells.csv')
assert len(b)==187 and b.checkpoint.nunique()==17 and b.benchmark.nunique()==11
assert len(w)==17 and w.documents.eq(62).all()
assert len(h)==640 and h.n.sum()==61440
assert c[c.category.str.startswith('components')].n.sum()==12800
assert c[c.category.isin(['head_pairs','pairs_extension'])].n.sum()==16896
assert c[c.category=='activation_patching'].n.sum()==512
assert len(q)==288 and q.cases_in_cell.sum()==2304 and q.decoded_n.sum()==864 and q.strict_exact.sum()==q.answer_line_exact.sum()==0
assert len(q[q.fixture=='clean'])==72 and q[q.fixture=='clean'].margin_mean.gt(0).all()
ids=json.loads((d/'S14_checkpoint_identities.json').read_text());assert len(ids)==17 and len({a['tensor_sha256'] for a in ids})==17
cx={}
for category,g in q.groupby('category'):
 t=g.pivot(index=['family','length','position'],columns='fixture',values='margin_mean');cx[category]={'fixture_means':g.groupby('fixture').margin_mean.mean().to_dict(),'clean_minus_near_miss_positive_cells':int((t.clean>t.near_miss).sum()),'missing_minus_conflict_positive_cells':int((t.missing>t.conflict).sum()),'cells_per_contrast':len(t),'clean_minus_near_miss_means_by_family':(t.clean-t.near_miss).groupby(level=0).mean().to_dict()}
head_sign={str(n):{'positive_significant':int(((g['mean']>0)&(g.p_holm<.05)).sum()),'negative_significant':int(((g['mean']<0)&(g.p_holm<.05)).sum())} for n,g in h[h.operation=='head_zero'].groupby('n')}
report={'matched_benchmark_rows':len(b),'checkpoint_count':len(ids),'distinct_frozen_tensor_hashes':len({x['tensor_sha256'] for x in ids}),'wiki_rows':len(w),'head_rows':len(h),'head_record_design':int(h.n.sum()),'context_cells':len(q),'context_likelihood_cases':int(q.cases_in_cell.sum()),'context_decoded_cases':int(q.decoded_n.sum()),'context_decoded_strict_successes':int(q.strict_exact.sum()),'context_answer_line_successes':int(q.answer_line_exact.sum()),'distinct_observed_benchmark_leaders':int(b.loc[b.groupby('benchmark').accuracy_pct.idxmax(),'checkpoint'].nunique()),'context_contrasts':cx,'zero_ablation_significant_sign_counts':head_sign,'scope':'Saved aggregate validation only; no new experiment or full raw-row recount.'}
print(json.dumps(report,indent=2))
