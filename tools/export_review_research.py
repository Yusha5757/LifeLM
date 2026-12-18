"""Extract numeric aggregates only from manifest-authenticated reduced audit archives.
Private review output, not authorization or recomputation of raw experiment shards.
"""
import argparse, hashlib, json, math, random, zipfile
from pathlib import Path

def sha(b): return hashlib.sha256(b).hexdigest()
class Archive:
 def __init__(self,p):
  self.z=zipfile.ZipFile(p); self.hash=sha(Path(p).read_bytes()); self.root=next(n for n in self.z.namelist() if n.endswith('/RESULTS_MANIFEST.json')).rsplit('/',1)[0]+'/'
  self.manifest={x['path']:x for x in json.loads(self.z.read(self.root+'RESULTS_MANIFEST.json'))['files']};self.checked={}
 def get(self,name):
  b=self.z.read(self.root+name);m=self.manifest[name];
  if len(b)!=m['bytes'] or sha(b)!=m['sha256']:raise ValueError('Source integrity mismatch: '+name)
  self.checked[name]=m['sha256'];return json.loads(b)
 def provenance(self,name):return {'file':name,'sha256':self.checked[name],'archive_sha256':self.hash}
FAMILIES=['historical','benchmarks','configuration','heads','components','pairs','patching','induction','logit_lens','cka','drift','spectra','context','assisted','optimization','numerical','efficiency','coverage','methodology']

def export(original,supplementary):
 o,s=Archive(original),Archive(supplementary);panels=[];checks=[]
 def panel(a,c,f,label,metric,unit,path,kind,rows,notes=()):
  if not rows:return
  clean=[]
  for r in rows:
   if not isinstance(r.get('value'),(float,int)) or not math.isfinite(r['value']):continue
   clean.append(r)
  panels.append(dict(family=f,campaign=c,label=label,metric=metric,unit=unit,kind=kind,rows=clean,source=a.provenance(path),status='review_only',limitations=['Reduced aggregate archive; raw-shard recomputation not performed.','No publication approval is implied.',*notes]))
 def row(label,value,n=None,ci=None,**kw):
  return dict(label=str(label),value=value,n=n,lo=ci[0] if ci else None,hi=ci[1] if ci else None,**kw)
 def value_at(a,p,keys):
  d=a.get(p)
  for k in keys:d=d[k]
  return d
 def checked(r,a,p,keys):checks.append((r,a,p,keys));return r
 p='BENCHMARK_SUMMARY.json';d=o.get(p)
 for k,v in d.items():
  if v.get('accuracy'):
   t=v['accuracy'];r=checked(row(k,t['value'],t['n'],t.get('wilson_95')),o,p,[k,'accuracy','value']);panel(o,'original','benchmarks',k,'Accuracy','fraction',p,'dot',[r],['Original panel only; Wilson interval.'])
 if d.get('wikitext',{}).get('bits_per_byte') is not None:
  t=d['wikitext'];panel(o,'original','benchmarks','WikiText-2','Bits per byte','bits/byte',p,'dot',[checked(row('final',t['bits_per_byte'],t['observations']['records']),o,p,['wikitext','bits_per_byte'])],['Per-document protocol; n is document count.'])
 p='statistics/figure_data.json';d=o.get(p);figure_meta={t['id']:t for t in o.get('FIGURE_MANIFEST.json') if 'metric' in t}
 mapping={'historical_bpb':('historical','Common-text BPB (original panel)','bits/byte','dot'),'historical_expanded_bpb':('historical','Expanded historical panel BPB','bits/byte','dot'),'heads':('heads','Zero ablation','Change in target NLL','heat'),'heads_mean':('heads','Mean ablation','Change in target NLL','heat'),'blocks':('components','Block ablation','reported effect','line'),'head_interactions':('pairs','Head interaction effects','reported effect','dot'),'patching':('patching','Patching effects','reported effect','dot'),'induction_causal':('induction','Induction causal effects','reported effect','dot'),'logit_lens':('logit_lens','Target token rank','rank','line'),'representations':('cka','Layer representation similarity','CKA','line'),'context':('context','Context retrieval utility','Utility','dot'),'assisted_accuracy':('assisted','Strict accuracy by arm','fraction','dot'),'weight_spectrum':('spectra','Embedding weight-delta singular spectrum','Singular value','line'),'confirmation':('optimization','Confirmation figure','Paired utility difference','dot'),'historical_latency':('efficiency','Historical latency','seconds','dot')}
 for k,(f,label,unit,kind) in mapping.items():
  rr=[]
  for i,t in enumerate(d[k]):
   extra={'series':str(t.get('group',''))}
   if kind=='heat':extra.update(zip(('layer','head'),map(int,str(t['x']).split('/'))))
   rr.append(checked(row(t['x'],t['y'],**extra),o,p,[k,i,'y']))
  panel(o,'original',f,figure_meta.get(k,{}).get('title',label),figure_meta.get(k,{}).get('metric',label),unit,p,kind,rr,['Source figure summary; sample size and uncertainty not supplied in this figure adapter.'])
 p='MATCHED_BENCHMARKS.json';d=s.get(p)
 for b,models in d.items():
  for key,unit in [('accuracy','fraction'),('byte_weighted_bpb','bits/byte')]:
   rr=[checked(row(m,v[key],v.get('n')),s,p,[b,m,key]) for m,v in models.items() if v.get(key) is not None];panel(s,'supplementary','benchmarks',b+' — '+key,key,unit,p,'dot',rr,['Matched panel; intervals of paired differences are not score intervals.'])
  rr=[]
  for m,v in models.items():
   t=v.get('accuracy_vs_final',{});
   if 'mean'in t:rr.append(checked(row(m,t['mean'],t['n'],t.get('ci95')),s,p,[b,m,'accuracy_vs_final','mean']))
  panel(s,'supplementary','benchmarks',b+' — paired difference vs Final','Accuracy difference','fraction',p,'dot',rr,['Paired difference interval, not marginal accuracy CI.'])
 p='EFFECTS.json';d=s.get(p)
 mp={'heads':'heads','heads_extension':'heads','components':'components','components_extension':'components','head_pairs':'pairs','pairs_extension':'pairs','activation_patching':'patching','induction_copy':'induction','induction_repeated_pattern':'induction'}
 for cat,f in mp.items():
  for op in sorted({t['operation'] for t in d if t['category']==cat}):
   rr=[]
   for i,t in enumerate(d):
    if t['category']==cat and t['operation']==op:rr.append(checked(row(t['pair'] or f"L{t['layer']} H{t['head']}" if t['head']>=0 else t['pair'] or f"L{t['layer']}",t['mean'],t['n'],t.get('ci95'),layer=t['layer'],head=t['head']),s,p,[i,'mean']))
   panel(s,'supplementary',f,cat+' / '+op,'Paired target effect','reported paired effect',p,'heat' if f=='heads' and len(rr)==160 else 'dot',rr,['Conditional on the evaluated prompt panels.'])
 p='CONTEXT_RESULTS.json';d=s.get(p)
 for fixture in sorted({t['fixture'] for t in d}):
  rr=[checked(row(f"{t['length']} / {t['position']} / family {t['family']}",t['likelihood_margin']['mean'],t['likelihood_margin']['n'],t['likelihood_margin']['ci95']),s,p,[i,'likelihood_margin','mean']) for i,t in enumerate(d) if t['fixture']==fixture];panel(s,'supplementary','context',fixture+' likelihood margins','Target likelihood margin','reported margin',p,'dot',rr,['Likelihood is not free-generation exact accuracy.'])
 p='ASSISTED_RESULTS.json';d=s.get(p)
 for key in ['strict_exact','answer_line_exact']:
  panel(s,'supplementary','assisted',key,key,'fraction',p,'dot',[checked(row(k,t[key],t['n']),s,p,[k,key]) for k,t in d.items()],['Deterministic tool results are not neural arithmetic capability.'])
 p='REPRESENTATION_SUMMARY.json';d=s.get(p)
 for m in sorted({t['model'] for t in d}):panel(s,'supplementary','cka',m,'Mean CKA','CKA',p,'line',[checked(row(t['layer'],t['mean_cka'],t['n_panels']),s,p,[i,'mean_cka']) for i,t in enumerate(d) if t['model']==m],['Small floating point overshoots are retained.'])
 p='SPECTRA_AND_DRIFT_SUMMARY.json';d=s.get(p)
 for key,f,metric,unit in [('component_drift','drift','relative_parameter_norm','relative norm'),('spectra','spectra','mean_captured_energy','fraction'),('spectra','spectra','median_stable_rank_estimate','rank')]:
  panel(s,'supplementary',f,metric,metric,unit,p,'dot',[checked(row(t['model']+' / '+str(t.get('component',t.get('rank_requested'))),t[metric],t.get('matrix_count')),s,p,[key,i,metric]) for i,t in enumerate(d[key])],['Relative norms are not the fraction of parameters changed.'] if f=='drift' else ['Approximate spectral summary, not full singular-value decomposition.'])
 p='NUMERICAL_SUMMARY.json';d=s.get(p)
 for k in ['max_abs_logit_error','mean_top_token_agreement']:panel(s,'supplementary','numerical',k,k,'absolute logit error' if k.startswith('max') else 'fraction',p,'dot',[checked(row(m,t[k],t['n']),s,p,[m,k]) for m,t in d.items()])
 p='CONFIRMATION_RESULTS.json';d=s.get(p);panel(s,'supplementary','optimization','Matched confirmation utility differences','Paired utility delta','fraction',p,'dot',[checked(row(t['id'],t['mean'],t['n'],t['ci95']),s,p,['candidates',i,'mean']) for i,t in enumerate(d['candidates'])],['No candidate promoted by this export.'])
 p='statistics/performance.json';d=o.get(p)
 for key in ['throughput_tokens_per_second','batch_end_to_end_seconds']:
  panel(o,'original','efficiency',key,key,'tokens/s' if key.startswith('throughput') else 'seconds',p,'dot',[checked(row(f"{t['device']}/{t['precision']}/cache {t['cache']}/batch {t['batch']}/{t['prompt_length']}/{t['output_length']}",t['quantiles'][key]['p50'],t['quantiles'][key]['n']),o,p,[i,'quantiles',key,'p50']) for i,t in enumerate(d) if t['quantiles'][key]['p50'] is not None],['Median, not a mean; no confidence interval supplied. Hardware and workload differ.'])
 p='RESOURCE_ACCOUNTING.json';d=s.get(p)
 for key in ['decode_throughput_including_prefill','median_seconds']:
  panel(s,'supplementary','efficiency',key,key,'tokens/s' if key.startswith('decode') else 'seconds',p,'dot',[checked(row('cache '+k,t[key],t.get('n')),s,p,['performance',k,key]) for k,t in d['performance'].items() if key in t],['Supplementary Kaggle GPU panel; not browser performance.'])
 p='CONFIGURATION_COVERAGE.json';d=o.get(p);statuses={}
 for k,t in d['parameters'].items():
  if t.get('availability') in ('internal','secret'):continue
  label=t.get('coverage_status','unknown');statuses[label]=statuses.get(label,0)+1
 panel(o,'original','configuration','Parameter coverage status','Parameters by recorded coverage status','fields',p,'dot',[row(k,v) for k,v in sorted(statuses.items())],['Counts are derived from source metadata; not a count of successful generation jobs. Values and private paths are excluded.'])
 oc=o.get('FINAL_SUMMARY.json')['categories'];sc=s.get('SESSION_COVERAGE.json')['coverage'];coverage=[]
 groups={'historical':(['historical_ladder'],[]),'benchmarks':(['standard_benchmarks'],['matched_benchmarks']),'heads':([],['heads','heads_extension']),'components':([],['components','components_extension']),'pairs':(['head_interactions'],['head_pairs','pairs_extension']),'patching':([],['activation_patching']),'induction':(['induction'],['induction']),'cka':(['representations'],['cross_cka','cross_cka_extension','representation']),'drift':(['weight_drift'],['drift','drift_extension']),'spectra':([],['spectrum','spectrum_extension']),'context':(['context'],['context','context_extension']),'assisted':(['assisted'],['assisted']),'optimization':(['confirmation','confirmation_extension'],['search_confirmation']),'numerical':(['correctness','numerical_sensitivity'],['numerical']),'efficiency':(['performance'],['efficiency']),'configuration':(['search_screen'],['search_dev_a','search_dev_b','search_stability'])}
 for f,(oo,ss) in groups.items():
  for a,c,d,keys in [(o,'original',oc,oo),(s,'supplementary',sc,ss)]:
   if keys:coverage.append(dict(family=f,campaign=c,completed=sum(d[k]['completed'] for k in keys),planned=sum(d[k]['planned'] for k in keys) if all('planned'in d[k] for k in keys) else None,unit=(next(iter({d[k].get('unit') for k in keys})) if len({d[k].get('unit') for k in keys})==1 and all(d[k].get('unit') for k in keys) else 'unit not recorded'),categories=keys,source=a.provenance('FINAL_SUMMARY.json' if c=='original' else 'SESSION_COVERAGE.json')))
 # Re-read 50 selected values against hashed source files; no raw shard claim.
 sampled=random.Random(42).sample(checks,min(50,len(checks)))
 for r,a,p,keys in sampled:assert r['value']==value_at(a,p,keys),(p,keys)
 return {'format':'lifelm-research-review/1','approved':False,'panels':panels,'coverage':coverage,'verification':{'source_files':{'original':o.checked,'supplementary':s.checked},'spot_checks':len(sampled),'seed':42,'raw_recomputed':False}}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('original');p.add_argument('supplementary');p.add_argument('output');a=p.parse_args();d=export(a.original,a.supplementary);Path(a.output).write_text(json.dumps(d,sort_keys=True,indent=2,allow_nan=False)+'\n');print(len(d['panels']),'panels;',d['verification']['spot_checks'],'source value checks passed')
