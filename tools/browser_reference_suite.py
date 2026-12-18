"""Generate private PyTorch reference cases using real registry-authenticated weights.
No uploads, no training, no sampled RNG equivalence claim.
"""
import argparse,json,hashlib
from pathlib import Path
import torch
from playground.server.lifelm_server.runtime.registry import Registry
from playground.server.lifelm_server.runtime.artifacts import ArtifactStore
from playground.server.lifelm_server.runtime.loader import load_model_from_safetensors
from lifelm_v02_week_3.inference.app import LifeLMApplication
from lifelm_v02_week_3.inference.engine import generate_text

class VariantOracle:
 """Native ORT CPU graph oracle; independent Python prompt/sampling/stop engine.
 FP32 original PyTorch oracle remains unchanged. For reduced storage, compare
 browser to the exact same artifact, not to the original FP32 predictions.
 """
 def __init__(self,directory,asset,m,t):
  import numpy as np,onnxruntime as ort
  self.np=np;d=Path(directory);self.manifest=json.loads((d/'manifest.private.json').read_text());v=self.manifest
  if v.get('format')!='lifelm-browser-candidate/1' or v.get('precision') not in ('fp16','int8','int4') or v.get('model_id')!=m.model_id or v.get('checkpoint_sha256')!=m.artifact['sha256'] or v.get('tokenizer_sha256')!=t.sha256:raise ValueError('Wrong variant identity')
  for f in v['files']:
   if f['file'] not in ('model.onnx','model.onnx.data'):raise ValueError('Unexpected variant file')
   p=d/f['file']
   with p.open('rb') as stream:sha=hashlib.file_digest(stream,'sha256').hexdigest()
   if sha!=f['sha256'] or p.stat().st_size!=f['bytes']:raise ValueError('Variant hash mismatch')
  self.config=asset.model.config
  opts=ort.SessionOptions();opts.intra_op_num_threads=2;opts.inter_op_num_threads=1
  self.session=ort.InferenceSession(str(d/'model.onnx'),sess_options=opts,providers=['CPUExecutionProvider'])
 def __call__(self,input_ids,use_cache=False,kv_cache=None,**kwargs):
  np=self.np;empty=np.empty((16,1,10,0,64),dtype=np.float32);k,v=kv_cache if kv_cache is not None else (empty,empty)
  logits,kn,vn=self.session.run(None,{'input_ids':input_ids.cpu().numpy(),'past_keys':k,'past_values':v})
  if not all(np.isfinite(x).all() for x in (logits,kn,vn)):raise RuntimeError('Nonfinite variant outputs')
  output=torch.from_numpy(logits).reshape(1,1,-1)
  return (output,(kn,vn)) if use_cache else output

def main():
 p=argparse.ArgumentParser();p.add_argument('--model-dir',required=True);p.add_argument('--model-id',default='final');p.add_argument('--output',required=True);p.add_argument('--variant',help='Hash-checked reduced-precision export directory');p.add_argument('--extended',action='store_true',help='Add real long-context and additional engine-loop cases');a=p.parse_args();torch.set_num_threads(2);registry=Registry('playground/registry/registry.json','playground/registry/registry.schema.json');m=registry.get_model(a.model_id);t=registry.get_tokenizer(m.tokenizer_id);store=ArtifactStore(a.model_dir);w=store.verify(m.artifact['filename'],m.artifact['sha256'],m.artifact['size_bytes']);tok=store.verify(t.filename,t.sha256);asset=load_model_from_safetensors(w,tok,m,t);model,tokenizer=asset.model,asset.tokenizer
 variant=VariantOracle(a.variant,asset,m,t) if a.variant else None
 if variant:model=variant
 cases=[('known-chat','The capital of France is',{},[]),('raw','Machine learning is',{'prompt_mode':'raw'},[]),('unicode','Unicode: café 😀 اردو 中文',{},[]),('cache-off','The capital of France is',{'kv_cache_enabled':False},[]),('no-repeat','Repeat the same word.',{'no_repeat_ngram_size':3},[]),('frequency-presence','Write a greeting.',{'frequency_penalty':0.2,'presence_penalty':0.2},[]),('full-context','hello hello hello',{'repetition_scope':'full_context'},[]),('eos-min','Write a short greeting.',{'min_new_tokens':4,'eos_suppression':True},[]),('raw-guard-off','The machine is',{'prompt_mode':'raw','repetition_guard':False,'repetition_penalty':1.0},[]),('qa','What is a tensor?',{'prompt_mode':'qa'},[]),('definition','gradient descent',{'prompt_mode':'definition'},[]),('forced','Write a greeting.',{'forced_answer_prefix':'Hello'},[]),('history','And what about attention?',{},[{'prompt':'What is a transformer?','text':'A neural network.','provenance':'native','reason':'eos'}]),('stop-token','Continue: hello',{'custom_stop_tokens':[tokenizer.encode(' hello').ids[0]],'forced_answer_prefix':' hello'},[]),('stop-string','Write a greeting.',{'forced_answer_prefix':'Hello','custom_stop_strings':['Hello']},[])]
 if a.extended:
  # Find a bounded raw string with an actual tokenizer length near each target.
  # No assumption that one character equals one token.
  def long_prompt(target):
   unit='𐍈 ';lo,hi,best=1,1000,''
   while lo<=hi:
    n=(lo+hi)//2;v=unit*n;length=len(tokenizer.encode(v).ids)
    if length<=target:best=v;lo=n+1
    else:hi=n-1
   if not best or len(tokenizer.encode(best).ids)<target-12:raise ValueError('Could not construct long prompt')
   return best
  for target in (64,512,1024,1900):cases.append((f'prefill-{target}',long_prompt(target),{'prompt_mode':'raw','max_new_tokens':4},[]))
  cases.extend([
   ('three-turn-history','How does it learn?',{'max_previous_turns':3,'history_token_budget':512},[{'prompt':q,'text':v,'provenance':'native','reason':'eos'} for q,v in [('What is a transformer?','A neural network.'),('What is a token?','A piece of text.'),('What is a gradient?','A derivative.')]]),
   ('long-history-drop','Next question?',{'max_previous_turns':10,'history_token_budget':2048},[{'prompt':('hello world '+str(i)+' ')*140,'text':'A response. '*18,'provenance':'native','reason':'eos'} for i in range(10)]),
   ('eos-suppression','Hello',{'eos_suppression':True},[]),
   ('few-shot','What is a tensor?',{'prompt_mode':'few_shot','few_shot_examples':[['What is a scalar?','A single number.']]},[]),
   ('worked-solution','2 plus 3',{'prompt_mode':'worked_solution'},[]),
   ('eos-stopping-off','Hello',{'eos_stopping':False,'max_new_tokens':8},[]),
   ('soft-stop','Complete this sentence.',{'soft_stop_tokens':4},[]),
  ])
 out=[]
 for name,prompt,patch,history in cases:
  patch={'max_new_tokens':16,**patch};app=LifeLMApplication({'temperature':0,'top_k':None,'top_p':1,'repetition_penalty':1.12,'repetition_window':64,'repetition_guard':True,'kv_cache_enabled':True,'optimized_inference':True,'prompt_mode':'chat','history_token_budget':384,'output_reservation':96,'seed':42,**patch},knowledge_enabled=False)
  for turn in history:app.conversation.add_turn(turn['prompt'],turn['text'])
  text,ids,dropped,truncated=app._pack_prompt(prompt,tokenizer,());options=app._generation_options(tokenizer,asset.eos_token_id)
  if variant:options["use_optimized"]=False # use the dynamic cache API, not PyTorch preallocation
  with torch.inference_mode():answer,generated,reason=generate_text(model,ids,tokenizer,seed=42,**options)
  if reason in ('time_limit','cancelled'):raise RuntimeError(f'Incomplete reference: {name}')
  out.append(dict(name=name,prompt=prompt,patch=patch,history=history,expected=dict(promptIds=ids,generatedIds=generated,text=answer,reason=reason)))
  print(name,reason,len(generated),flush=True)
 result={'format':'lifelm-browser-reference/1','modelId':a.model_id,'checkpointSha256':w.sha256,'tokenizerSha256':tok.sha256,'torch':str(torch.__version__),'cases':out}
 if variant:
  v=variant.manifest;files={x['file']:x['sha256'] for x in v['files']};result.update(precision=v['precision'],referenceEngine='onnxruntime-cpu-python-sampler',graphSha256=files['model.onnx'],weightsSha256=files['model.onnx.data'])
 else:result.update(precision='fp32',referenceEngine='pytorch')
 Path(a.output).write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n');print('Reference cases:',len(out))
if __name__=='__main__':main()
