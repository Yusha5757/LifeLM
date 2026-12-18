import {precisionOf,validatePrecisionManifest} from './precision.mjs';
import {LifeLMByteBPE} from '../runtime/byte_bpe.mjs';
import {verifiedFile} from '../runtime/verified_file.mjs';
import {configWith,packPrompt} from './config.mjs';
import {selectToken,seeded,stopping} from './sampling.mjs';
let session=null,tokenizer=null,identity=null,checkpoint=null,artifactIdentity=null,ort=null,busy=false,activeGeneration=null,cancelRequested=false;
const send=(id,type,payload={})=>self.postMessage({id,type,...payload});
const now=()=>performance.now();
const yieldMessages=()=>new Promise(resolve=>setTimeout(resolve,0));
async function load(id,data){
 const {manifest,files,expected}=data;
 if(manifest?.format!=='lifelm-browser-candidate/1'||manifest.model_id!==expected.model_id||manifest.checkpoint_sha256!==expected.checkpoint_sha256||manifest.tokenizer_sha256!==expected.tokenizer_sha256)throw Error('Model identity mismatch');
 const precision=validatePrecisionManifest(manifest);if(precision!==precisionOf(expected))throw Error('Weight precision mismatch');
 const c=manifest.architecture;if(c?.vocab_size!==16384||c.d_model!==640||c.num_heads!==10||c.transformer_blocks!==16||c.context_length!==2048)throw Error('Architecture mismatch');
 const started=now();send(id,'state',{state:'verifying',message:'Verifying tokenizer, graph and weights'});
 const graph=await verifiedFile(files.graph,manifest.files.find(x=>x.file==='model.onnx'),25_000_000);
 const weights=await verifiedFile(files.weights,manifest.files.find(x=>x.file==='model.onnx.data'),500_000_000);
 const bytes=await verifiedFile(files.tokenizer,{bytes:files.tokenizer.size,sha256:expected.tokenizer_sha256},4_000_000);
 tokenizer=new LifeLMByteBPE(JSON.parse(new TextDecoder().decode(bytes)));
 send(id,'state',{state:'initializing',message:`Creating ${precision.toUpperCase()} weights / FP32 compute WASM session`});
 // A self-hosted, version-matched module and its binaries are staged by the build tool.
 ort=await import(/* @vite-ignore */ new URL('/ort/ort.wasm.min.mjs',self.location.origin).href);
 ort.env.wasm.wasmPaths=new URL('/ort/',self.location.origin).href;ort.env.wasm.numThreads=1;
 session=await ort.InferenceSession.create(graph,{executionProviders:['wasm'],externalData:[{path:'model.onnx.data',data:weights}]});
 identity=manifest.model_id;checkpoint=manifest.checkpoint_sha256;artifactIdentity={precision,graphSha256:manifest.files.find(x=>x.file==='model.onnx').sha256,weightsSha256:manifest.files.find(x=>x.file==='model.onnx.data').sha256,tokenizerSha256:manifest.tokenizer_sha256};send(id,'done',{result:{modelId:identity,precision,loadMs:now()-started,backend:'wasm',threads:1}});
}
async function generate(id,data){
 if(!session||identity!==data.modelId||artifactIdentity.precision!==precisionOf(data))throw Error('Model is not loaded');
 activeGeneration=id;cancelRequested=false;
 const c=configWith(data.patch),packed=packPrompt(tokenizer,data.prompt,c,data.history),ids=packed.ids;
 const forced=[...c.forced_token_ids];if(c.forced_answer_prefix){if(forced.length||c.forced_first_token!==null)throw Error('Choose a single forced prefix');forced.push(...tokenizer.encode(c.forced_answer_prefix));}if(c.forced_first_token!==null){if(forced.length&&forced[0]!==c.forced_first_token)throw Error('Conflicting forced tokens');if(!forced.length)forced.push(c.forced_first_token);}
 if(forced.some(i=>i===0||c.banned_tokens.includes(i)||c.allowed_tokens&&!c.allowed_tokens.includes(i)))throw Error('Forced prefix violates constraints');if(forced.length>c.max_new_tokens)throw Error('Forced prefix exceeds generation budget');
 const actualSeed=c.randomize_seed||c.seed===-1?crypto.getRandomValues(new Uint32Array(1))[0]:c.seed;
 const random=seeded(actualSeed);let generated=[],reason='max_tokens',text='',k=null,v=null,first=null,prefillMs=null,steps=[],started=now();
 const empty=()=>new ort.Tensor('float32',new Float32Array(0),[16,1,10,0,64]);
 send(id,'state',{state:'processing',message:`Processing ${ids.length} prompt tokens`,promptIds:ids});
 try{for(let step=0;step<c.max_new_tokens;step++){
  await yieldMessages();if(cancelRequested){reason='cancelled';break;}
  if(now()-started>=60000){reason='time_limit';break;}
  const before=now(),input=c.kv_cache_enabled&&step?generated.slice(-1):[...ids,...generated];
  const x=new ort.Tensor('int64',BigInt64Array.from(input,BigInt),[1,input.length]);if(!k){k=empty();v=empty();}
  let out;const inferenceStart=now();try{out=await session.run({input_ids:x,past_keys:k,past_values:v});}finally{x.dispose?.();k?.dispose?.();v?.dispose?.();k=v=null;}
  if(step===0)prefillMs=now()-inferenceStart;k=out.present_keys;v=out.present_values;let next;
  await yieldMessages();if(cancelRequested){out.logits.dispose?.();reason='cancelled';break;}
  try{if(out.logits.data.length!==16384)throw Error('Unexpected logits shape');next=selectToken(out.logits.data,c,ids,generated,random,forced[step]??null,c.eos_suppression&&generated.length<2&&!tokenizer.decode(generated).trim());}finally{out.logits.dispose?.();}
  if(!c.kv_cache_enabled){k.dispose?.();v.dispose?.();k=v=null;}
  if(now()-started>=60000){reason='time_limit';break;}
  if(first===null)first=now()-started;if(next.id===0&&c.eos_stopping){reason='eos';break;}
  generated.push(next.id);text=tokenizer.decode(generated);const stop=stopping(generated,text,c);text=stop.reason==='stop_token'&&c.stop_string_display==='trim'?tokenizer.decode(generated.slice(0,-1)):stop.text;
  const stepInfo={id:next.id,ms:now()-before};if(step<c.diagnostic_steps){if(c.collect_probabilities)stepInfo.probability=next.probability;if(c.collect_entropy)stepInfo.entropy=next.entropy;if(c.collect_top_k)stepInfo.top=next.top;}steps.push(stepInfo);
  send(id,'token',{text,generatedIds:[...generated],metrics:{firstTokenMs:first,prefillMs,totalMs:now()-started},step:stepInfo});if(stop.reason){reason=stop.reason;break;}
 }send(id,'done',{result:{text,generatedIds:generated,promptIds:ids,promptText:packed.text,reason,provenance:forced.length?'forced':'native',modelId:identity,checkpointSha256:checkpoint,...artifactIdentity,backend:'wasm',metrics:{firstTokenMs:first,prefillMs,totalMs:now()-started},steps,seed:actualSeed,rng:c.temperature===0?'greedy':'mulberry32-browser',truncated:packed.truncated,historyDropped:packed.dropped,kvCache:c.kv_cache_enabled}});}
 finally{k?.dispose?.();v?.dispose?.();}
}
self.onmessage=async({data})=>{const {id,action}=data;if(action==='cancel'){if(activeGeneration===id)cancelRequested=true;return;}if(busy){send(id,'error',{message:'Runtime busy'});return;}busy=true;try{if(action==='load')await load(id,data);else if(action==='generate')await generate(id,data);else if(action==='inspect'){if(!tokenizer)throw Error('Tokenizer not ready');const p=packPrompt(tokenizer,data.prompt,configWith(data.patch),data.history);send(id,'done',{result:{...p,tokens:p.ids.map(x=>tokenizer.decode([x],{skipSpecial:false}))}});}else throw Error('Unknown worker action');}catch(e){send(id,'error',{message:e instanceof Error?e.message:'Runtime error'});}finally{busy=false;activeGeneration=null;cancelRequested=false;}};
