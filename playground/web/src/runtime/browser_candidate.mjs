/** Private browser feasibility harness, NOT the complete public adapter.
 * Implements only the locked greedy/FP32/native chat/raw path and an explicit
 * cache comparison. Any wider settings must be implemented + tested separately.
 */
import {LifeLMByteBPE} from './byte_bpe.mjs';
import {verifiedFile} from './verified_file.mjs';
export {verifiedFile} from './verified_file.mjs';
export function greedyNext(logits,generated){
 const scores=Float32Array.from(logits);if(scores.some(x=>Number.isNaN(x)||x===Infinity))throw Error('Invalid logits');
 for(const id of new Set(generated.slice(-64))){if(id===0)continue;if(id<0||id>=scores.length)throw Error('Invalid history ID');scores[id]=scores[id]>=0?scores[id]/1.12:scores[id]*1.12;}
 let best=-1,max=-Infinity;for(let i=0;i<scores.length;i++)if(scores[i]>max){best=i;max=scores[i]};if(best<0)throw Error('No eligible token');return best;
}
export function repetitionGuard(ids){for(let span=8;span<=32;span++){if(ids.length<span*3)continue;const tail=ids.slice(-span*3);if(tail.every((v,i)=>v===tail[i%span]))return true;}return false;}
export function packCandidatePrompt(tokenizer,prompt,mode,maxNewTokens){
 if(typeof prompt!=='string'||!prompt.trim()||Array.from(prompt).length>2000)throw Error('Invalid prompt');
 if(!['chat','raw'].includes(mode)||!Number.isInteger(maxNewTokens)||maxNewTokens<1||maxNewTokens>160)throw Error('Unsupported lab settings');
 const text=mode==='chat'?`User: ${prompt}\nAssistant:`:prompt;const ids=tokenizer.encode(text);
 if(!ids.length||ids.includes(0)||ids.length+Math.max(maxNewTokens,96)>2048)throw Error('Prompt exceeds supported context or contains reserved token');return ids;
}
export async function runCandidate({ort,manifest,files,prompt,mode='chat',maxNewTokens=96,kvCache=true,onProgress=()=>{},onToken=()=>{},cancelled=()=>false}){
 if(manifest?.format!=='lifelm-browser-candidate/1'||!manifest.files?.length)throw Error('Expected private export manifest');
 const c=manifest.architecture;
 if(c?.vocab_size!==16384||c.d_model!==640||c.num_heads!==10||c.transformer_blocks!==16||c.context_length!==2048)throw Error('Unexpected model architecture');
 if(typeof kvCache!=='boolean')throw Error('Invalid cache setting');
 const graphRec=manifest.files.find(x=>x.file==='model.onnx'),dataRec=manifest.files.find(x=>x.file==='model.onnx.data');
 onProgress('Verifying tokenizer');const tokenizerBytes=await verifiedFile(files.tokenizer,{bytes:files.tokenizer.size,sha256:manifest.tokenizer_sha256},4_000_000);
 const tokenizer=new LifeLMByteBPE(JSON.parse(new TextDecoder().decode(tokenizerBytes)));
 const ids=packCandidatePrompt(tokenizer,prompt,mode,maxNewTokens);
 if(cancelled())throw Error('Cancelled');onProgress('Verifying graph and weights (approximately 400 MB)');
 const graph=await verifiedFile(files.graph,graphRec,25_000_000),weights=await verifiedFile(files.weights,dataRec,500_000_000);
 if(cancelled())throw Error('Cancelled');onProgress('Initializing WASM runtime');
 ort.env.wasm.numThreads=1;
 const session=await ort.InferenceSession.create(graph,{executionProviders:['wasm'],externalData:[{path:'model.onnx.data',data:weights}]});
 let k,v,generated=[],reason='max_tokens',started=performance.now(),firstTokenMs=null;
 const empty=()=>new ort.Tensor('float32',new Float32Array(0),[16,1,10,0,64]);
 try{
  for(let step=0;step<maxNewTokens;step++){
   if(cancelled()){reason='cancelled';break;}if(performance.now()-started>=60000){reason='time_limit';break;}
   const input=kvCache&&step?generated.slice(-1):[...ids,...generated];
   const x=new ort.Tensor('int64',BigInt64Array.from(input,BigInt),[1,input.length]);
   if(!kvCache||step===0){k=empty();v=empty()}
   const result=await session.run({input_ids:x,past_keys:k,past_values:v});
   x.dispose?.();k.dispose?.();v.dispose?.();k=result.present_keys;v=result.present_values;
   if(cancelled()){result.logits.dispose?.();reason='cancelled';break;}if(performance.now()-started>=60000){result.logits.dispose?.();reason='time_limit';break;}
   if(result.logits.dims?.[1]!==16384||result.logits.data.length!==16384)throw Error('Unexpected logits shape');
   const next=greedyNext(result.logits.data,generated);result.logits.dispose?.();
   if(firstTokenMs===null)firstTokenMs=performance.now()-started;
   if(next===0){reason='eos';break;}generated.push(next);onToken({text:tokenizer.decode(generated),tokenId:next,generatedTokens:generated.length});
   if(repetitionGuard(generated)){reason='repetition';break;}
   if(!kvCache){k.dispose?.();v.dispose?.();k=v=null;}
  }
  return {text:tokenizer.decode(generated),promptIds:ids,generatedIds:generated,reason,metrics:{firstTokenMs,totalMs:performance.now()-started},provenance:'native',modelId:manifest.model_id,checkpointSha256:manifest.checkpoint_sha256,backend:'wasm',status:'private_candidate'};
 }finally{k?.dispose?.();v?.dispose?.();await session.release();}
}
