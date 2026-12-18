"""Build deterministic small-vector reference fixtures from the original sampler."""
import argparse,json,random
from pathlib import Path
import torch
from lifelm_v02_week_3.inference.sampling import sample_next

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',default='playground/web/tests/fixtures/browser-probability-reference.json');a=p.parse_args();rng=random.Random(42);torch.set_num_threads(1)
 variants=[{'temperature':.7},{'temperature':.8,'top_k':3},{'temperature':.9,'top_p':.71},{'temperature':.8,'min_p':.25},{'temperature':.7,'eta':.15},{'temperature':1.,'epsilon':.08},{'temperature':.85,'typical_p':.72},{'temperature':.8,'frequency_penalty':.3,'presence_penalty':.15},{'temperature':.9,'no_repeat_ngram_size':2},{'temperature':.8,'logit_bias':{'3':1.5},'banned_tokens':[2]},{'temperature':.8,'allowed_tokens':[1,3,5]},{'temperature':.85,'forced_token_ids':[3]}]
 rows=[]
 for j,variant in enumerate(variants):
  for i in range(10):
   logits=[rng.uniform(-3,3)+k*.001 for k in range(8)];hist=[1,3,1,2,1];patch={'temperature':.8,'top_p':1.,'repetition_penalty':1.12,'repetition_window':64,'collect_top_k':8,**variant};kwargs={k:v for k,v in patch.items() if k not in ('collect_top_k','forced_token_ids')};kwargs['logit_bias']={int(k):v for k,v in kwargs.get('logit_bias',{}).items()};kwargs['forced_id']=patch.get('forced_token_ids',[None])[0];d={};sample_next(torch.tensor(logits),torch.Generator().manual_seed(42),recent_ids=hist,diagnostics=d,diagnostic_top_k=8,**kwargs);probs=[0.]*len(logits)
   for t in d['sampling']['top']:probs[t['id']]=t['probability']
   rows.append(dict(name=f'{j}-{i}',logits=logits,generated=hist,patch=patch,expected=probs))
 Path(a.output).write_text(json.dumps(rows,indent=2)+'\n');print(len(rows),'PyTorch filtered probability vectors')
if __name__=='__main__':main()
