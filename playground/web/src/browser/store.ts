import {create} from 'zustand'
import {precisionOf,recordKey,variantKey,Precision} from './precision.mjs'
import meta from './metadata.json'
import {changedConfig,configWith,Config} from './config.mjs'
import {artifactParts,DownloadError,fetchVerified,optionalStorage,validateCatalog} from './artifacts.mjs'
import {isCalculationRequest} from './routing.mjs'
import {calculateExact} from '../runtime/calculator.mjs'
export type Model=typeof meta.models[number]
export type Result={text:string;promptIds?:number[];generatedIds?:number[];promptText?:string;reason:string;provenance:string;modelId:string;precision?:Precision;metrics?:{firstTokenMs:number|null;prefillMs?:number|null;totalMs:number};steps?:any[];seed?:number;rng?:string;kvCache?:boolean;truncated?:boolean;historyDropped?:number;config?:Config}
export type Turn=Result & {prompt:string;mode:string}
export type Session={id:string;name:string;turns:Turn[];draft:string}
export type Asset={manifest:any;files:{graph:Blob;weights:Blob;tokenizer:Blob}}
export const modelList=meta.models
export const privateMode=import.meta.env.VITE_PRIVATE_BROWSER==='true'
export const freshConfig=()=>configWith()
let fallbackId=0;const id=()=>globalThis.crypto?.randomUUID?.()||`local-session-${++fallbackId}`
const newSession=():Session=>({id:id(),name:'New session',turns:[],draft:''})
let worker:Worker|null=null,activeReject:((e:Error)=>void)|null=null,controller:AbortController|null=null,request=0,loaded:string|null=null
let activePreview:Result|null=null
let activeAction:string|null=null
const cacheName='lifelm-verified-artifacts-v1'
const storageWarning = 'Model ready. Browser storage is unavailable, so another download may be needed after refreshing.'
type Part = typeof artifactParts[number][0]
let pendingArtifacts: {key:string;files:Map<Part,Blob>}|null = null
let catalogRequest: Promise<void>|null = null
let cacheRevision = 0

function diagnostic(error:unknown):string {
 if(error instanceof DownloadError&&error.cause) return `${error.message} (${String(error.cause)})`
 if(error instanceof Error) return error.message
 return String(error)
}

function loadMessage(error:unknown, stage:string) {
 if(error instanceof DownloadError) {
  if(error.retryAfter>5000) return 'The model host asked us to wait. Try the download again in a moment.'
  return error.retryable
   ? 'Couldn’t reach the model host or finish the download. Check your connection and retry.'
   : 'The model host couldn’t serve this file. Try another precision or try again later.'
 }
 if(stage==='initializing') return 'The browser couldn’t initialize this model. Free some device memory or try another device.'
 if(stage==='unsupported') return 'Use a browser with WebAssembly and module workers over HTTPS or localhost.'
 if(stage==='verifying') return 'The model files failed verification. Retry the download or choose another precision.'
 return 'This model couldn’t be loaded. Try again or choose another precision.'
}

async function openCache(onFailure?:(e:unknown)=>void,signal?:AbortSignal) {
 return optionalStorage(() => globalThis.caches.open(cacheName), null, onFailure, signal)
}

async function cachedVariants(cache:Cache, records:any[], onFailure:(e:unknown)=>void,signal?:AbortSignal) {
 const keys = await optionalStorage(() => cache.keys(), [], onFailure, signal)
 const urls = new Set(keys.map(key => key.url))
 return records.filter(record => !record.private && artifactParts.every(([part]) =>
  urls.has(new URL(record[part].url, location.origin).href)
 )).map(recordKey)
}

function destroy(){worker?.terminate();worker=null;loaded=null;activeReject?.(new Error('Cancelled'));activeReject=null;activeAction=null;controller?.abort();controller=null}
function rpc(action:string,data:any,onEvent:(m:any)=>void=()=>{}):Promise<any>{
 if(activeReject)throw Error('Runtime busy');if(!worker)worker=new Worker(new URL('./worker.mjs',import.meta.url),{type:'module'});
 const w=worker,n=++request;activeAction=action;return new Promise((resolve,reject)=>{let timer:ReturnType<typeof setTimeout>;const cleanup=()=>{clearTimeout(timer);activeReject=null;activeAction=null;w.onmessage=null;w.onerror=null};const fail=(e:Error)=>{cleanup();reject(e)};activeReject=fail;timer=setTimeout(()=>{w.terminate();worker=null;loaded=null;fail(new Error(action==='generate'?'Runtime timed out; try a shorter prompt or context on this device':'Runtime timed out'))},action==='load'?180000:action==='generate'?65000:15000);w.onmessage=({data:m})=>{if(m.id!==n)return;if(m.type==='done'){cleanup();resolve(m.result)}else if(m.type==='error')fail(new Error(m.message));else onEvent(m)};w.onerror=e=>{w.terminate();worker=null;loaded=null;fail(new Error(e.message||'Worker failed'))};try{w.postMessage({id:n,action,...data})}catch(e){fail(e instanceof Error?e:new Error(String(e)))}})
}

interface Store{modelId:string;precisions:Record<string,Precision>;loadedPrecision:Precision|null;setPrecision:(id:string,p:Precision)=>void;patch:Config;sessionId:string;sessions:Session[];calculator:boolean;inspector:boolean;state:string;message:string;progress:number;loadedModel:string|null;loadMs:number|null;busy:boolean;catalog:any[];catalogError:string;assets:Record<string,Asset>;last:Result|null;partial:Result|null;error:string;diagnostics:string;storageNotice:string;dismissStorageNotice:()=>void;cached:string[];setPatch:(p:Config)=>void;setModel:(s:string)=>void;setCalculator:(v:boolean)=>void;toggleInspector:()=>void;setDraft:(v:string)=>void;newSession:()=>void;selectSession:(s:string)=>void;rename:(s:string,n:string)=>void;remove:(s:string)=>void;clear:()=>void;undo:()=>void;init:()=>Promise<void>;attach:(a:Asset)=>void;load:(s:string,p?:Precision)=>Promise<void>;prepare:(s:string,p?:Precision)=>Promise<void>;run:(prompt:string,model:string,patch:Config,history:Turn[],calc:boolean,cb?:(r:Result)=>void,p?:Precision)=>Promise<Result>;chat:()=>Promise<void>;stop:()=>void;unload:()=>void;clearCache:()=>Promise<void>;inspect:(p:string,c:Config,h:Turn[])=>Promise<any>}
let undoSessions:Session[]|null=null
const firstSession=newSession()
export const useBrowser=create<Store>((set,get)=>({
 modelId:'final',precisions:{},setPrecision:(id,p)=>{if(!get().busy)set(s=>({precisions:{...s.precisions,[id]:p},error:''}))},patch:{},sessionId:firstSession.id,sessions:[firstSession],calculator:true,inspector:window.innerWidth>=1200,state:'not_loaded',message:'No model loaded',progress:0,loadedModel:null,loadedPrecision:null,loadMs:null,busy:false,catalog:[],catalogError:'',assets:{},last:null,partial:null,error:'',diagnostics:'',storageNotice:'',dismissStorageNotice:()=>set({storageNotice:''}),cached:[],
 setPatch:p=>set({patch:changedConfig(configWith(p))}),setModel:s=>{if(get().busy)return;set({modelId:s,error:''})},setCalculator:calculator=>set({calculator}),toggleInspector:()=>set(s=>({inspector:!s.inspector})),
 setDraft:v=>set(s=>({sessions:s.sessions.map(t=>t.id===s.sessionId?{...t,draft:Array.from(v).slice(0,2000).join('')}:t)})),newSession:()=>{if(get().busy||get().sessions.length>=50)return;const n=newSession();set(s=>({sessions:[n,...s.sessions],sessionId:n.id}))},selectSession:sessionId=>{if(!get().busy)set({sessionId})},rename:(s,n)=>{if(n.trim()&&n.length<=80)set(x=>({sessions:x.sessions.map(t=>t.id===s?{...t,name:n.trim()}:t)}))},remove:s=>{if(get().busy)return;undoSessions=get().sessions;let sessions=get().sessions.filter(t=>t.id!==s);if(!sessions.length)sessions=[newSession()];set({sessions,sessionId:s===get().sessionId?sessions[0].id:get().sessionId})},clear:()=>{if(get().busy)return;undoSessions=get().sessions;set(s=>({sessions:s.sessions.map(t=>t.id===s.sessionId?{...t,turns:[]}:t)}))},undo:()=>{if(undoSessions&&!get().busy){set({sessions:undoSessions,sessionId:undoSessions.some(s=>s.id===get().sessionId)?get().sessionId:undoSessions[0].id});undoSessions=null}},
 init:()=>{
  if(catalogRequest) return catalogRequest
  catalogRequest = (async()=>{
   set({catalogError:''})
   let models:any[]
   try {
    const r=await fetch('/browser-catalog.json',{credentials:'omit'})
    if(!r.ok) throw Error(`Catalog unavailable (HTTP ${r.status})`)
    const c=validateCatalog(await r.json())
    if(privateMode) {
     const local=await fetch('/private-catalog.json',{credentials:'omit'})
     if(local.ok) {
      const p=validateCatalog(await local.json(),true)
      c.models=[...p.models,...c.models.filter((m:any)=>!p.models.some((x:any)=>recordKey(x)===recordKey(m)))]
     }
    }
    for(const m of c.models) {
     const x=modelList.find(v=>v.model_id===m.model_id)
     if(!x||m.checkpoint_sha256!==x.checkpoint_sha256||m.tokenizer_sha256!==meta.tokenizer_sha256) throw Error('Catalog identity does not match registry')
    }
    models=c.models
    set({catalog:models})
   } catch(e) {
    set({catalogError:'Couldn’t load the model catalog. Check your connection and retry.',diagnostics:diagnostic(e)})
    return
   }
   const revision=cacheRevision
   const cache=await openCache()
   if(cache) {
    const cached=await cachedVariants(cache,models,()=>{})
    if(revision===cacheRevision) set({cached})
   }
  })().finally(()=>{catalogRequest=null})
  return catalogRequest
 },
 attach:a=>{if(!privateMode||get().busy)throw Error('Private attachment is disabled');const m=modelList.find(x=>x.model_id===a.manifest.model_id);if(!m||a.manifest.checkpoint_sha256!==m.checkpoint_sha256||a.manifest.tokenizer_sha256!==meta.tokenizer_sha256)throw Error('Manifest does not match registry');const p=precisionOf(a.manifest);set(s=>({assets:{...s.assets,[variantKey(m.model_id,p)]:a},precisions:{...s.precisions,[m.model_id]:p},modelId:m.model_id,error:''}))},
 load:async(modelId,precision=get().precisions[modelId]||'fp32')=>{
  const key=variantKey(modelId,precision)
  if(loaded===key&&worker) return
  destroy()
  const revision=++cacheRevision
  if(pendingArtifacts?.key!==key) pendingArtifacts=null
  const operation=new AbortController()
  controller=operation
  const {signal}=operation
  set({loadedModel:null,loadedPrecision:null,loadMs:null,progress:0,state:'preparing',message:'Preparing model',error:'',diagnostics:'',storageNotice:''})
  let storageDetail=''
  const storageFailed=(e:unknown)=>{storageDetail ||= diagnostic(e)}
  try {
   if(typeof Worker!=='function'||typeof WebAssembly!=='object'||!globalThis.crypto?.subtle) {
    set({state:'unsupported'})
    throw Error('Required browser capabilities unavailable')
   }
   let asset=get().assets[key]
   const model=modelList.find(x=>x.model_id===modelId)
   if(!model?.checkpoint_sha256) throw Error('Checkpoint is unavailable')
   if(!asset) {
    const rec=get().catalog.find(x=>recordKey(x)===key)
    if(!rec) throw Error('Model not approved or published')
    if(pendingArtifacts?.key!==key) pendingArtifacts={key,files:new Map()}
    const {files}=pendingArtifacts
    const cache=!rec.private ? await openCache(storageFailed,signal) : null
    signal.throwIfAborted()
    const total=artifactParts.reduce((sum,[part])=>sum+rec[part].bytes,0)
    let completed=0
    let lastUpdate=0
    for(const [part,cap] of artifactParts) {
     let blob=files.get(part)
     if(!blob) {
      blob=await fetchVerified(rec[part],cap,{
       signal,cache,onCacheFailure:storageFailed,
       allowPrivate:privateMode&&rec.private===true,allowManifest:part==='manifest',
       onProgress:n=>{
        const now=performance.now()
        if(n===0||now-lastUpdate>=100) {
         lastUpdate=now
         set({state:'downloading',progress:(completed+n)/total,message:`Downloading ${((completed+n)/1e6).toFixed(1)} / ${(total/1e6).toFixed(1)} MB`})
        }
       },
       onRetry:(attempt,totalAttempts)=>set({state:'retrying',progress:completed/total,message:`Connection interrupted. Retrying download (${attempt}/${totalAttempts})…`}),
       onVerifying:()=>set({state:'verifying',message:'Verifying model file integrity'})
      })
      files.set(part,blob)
     }
     completed+=blob.size
    }
    set({state:'verifying',message:'Verifying model manifest'})
    const manifest=JSON.parse(await files.get('manifest')!.text())
    for(const [name,part] of [['model.onnx','graph'],['model.onnx.data','weights']]) {
     const entry=manifest.files?.find((x:any)=>x.file===name)
     if(entry?.sha256!==rec[part].sha256||entry?.bytes!==rec[part].bytes) throw Error('Manifest differs from approved catalog')
    }
    asset={manifest,files:{graph:files.get('graph')!,weights:files.get('weights')!,tokenizer:files.get('tokenizer')!}}
    if(cache) {
     const cached=await cachedVariants(cache,get().catalog,storageFailed,signal)
     if(revision===cacheRevision) set({cached})
    }
   }
   signal.throwIfAborted()
   const result=await rpc('load',{...asset,expected:{model_id:modelId,precision,checkpoint_sha256:model.checkpoint_sha256,tokenizer_sha256:meta.tokenizer_sha256}},x=>{
    if(x.type==='state') set({state:x.state,message:x.state==='initializing'?'Initializing inference runtime':x.message})
   })
   loaded=key
   pendingArtifacts=null
   set({loadedModel:modelId,loadedPrecision:precision,loadMs:result.loadMs,state:'ready',message:'Ready',progress:1,
    storageNotice:storageDetail?storageWarning:'',diagnostics:storageDetail})
  } catch(e) {
   const cancelled=signal.aborted
   const stage=get().state
   destroy()
   set({loadedModel:null,loadedPrecision:null,state:cancelled?'cancelled':'error',
    message:cancelled?'Model load cancelled':'Model load failed',error:cancelled?'':loadMessage(e,stage),
    diagnostics:cancelled?'':diagnostic(e)})
   throw e
  } finally {
   if(controller===operation) controller=null
  }
 },
 prepare:async(modelId,precision)=>{
  if(get().busy) return
  set({busy:true})
  try {await get().load(modelId,precision)} catch { /* load reports the cause */ }
  finally {set({busy:false})}
 },
 run:async(prompt,modelId,patch,history,calc,cb,precision=get().precisions[modelId]||'fp32')=>{if(get().busy)throw Error('Another generation is running');if(!prompt.trim()||Array.from(prompt).length>2000)throw Error('Enter 1–2000 characters');const c=configWith(patch);set({busy:true,partial:null,error:''});activePreview=null;try{if(calc&&!c.native_only_mode&&isCalculationRequest(prompt)){let result:Result;try{const out=calculateExact(prompt,c.decimal_places);result={text:out.text,reason:'computed',provenance:'calculator',modelId:'calculator',config:c}}catch(e){result={text:String(e),reason:'calculator_error',provenance:'calculator',modelId:'calculator',config:c}}set({last:result});return result;}
 await get().load(modelId,precision);set({state:'processing',message:'Processing prompt'});const result=await rpc('generate',{modelId,precision,prompt,patch:changedConfig(c),history},m=>{if(m.type==='state')set({state:m.state,message:m.message});if(m.type==='token'){activePreview={text:m.text,generatedIds:m.generatedIds,reason:'generating',provenance:'native',modelId,precision,metrics:m.metrics,config:c};set({partial:activePreview,state:'generating',message:'Generating'});cb?.(activePreview);}});const final={...result,config:c};set({last:final,state:final.reason==='cancelled'?'cancelled':'ready',message:final.reason==='cancelled'?'Stopped · model retained':final.reason==='time_limit'?'Time limit reached · try a shorter prompt':'Ready',partial:null});return final;
 }catch(e){if(get().state==='cancelled'){const r:Result={...(activePreview||{text:'',provenance:'native',modelId,precision}),reason:'cancelled',config:c};set({last:r,state:'cancelled',message:'Stopped',partial:null});return r;}const valid=loaded===variantKey(modelId,precision)&&!!worker;if(!valid)destroy();set({loadedModel:valid?modelId:null,loadedPrecision:valid?precision:null,error:get().error||'Generation could not finish. Try again or shorten the prompt.',diagnostics:diagnostic(e),state:'error',message:valid?'Generation failed':'Model load failed'});throw e;}finally{set({busy:false});activePreview=null;}},
 chat:async()=>{const s=get(),session=s.sessions.find(t=>t.id===s.sessionId)!;if(!session.draft.trim()||s.busy)return;if(session.turns.length>=100){set({error:'Session limit reached. Start a new session.'});return;}const prompt=session.draft;try{const result=await s.run(prompt,s.modelId,s.patch,session.turns,s.calculator);set(x=>({sessions:x.sessions.map(t=>t.id===session.id?{...t,draft:t.draft===prompt?'':t.draft,name:t.turns.length?t.name:prompt.slice(0,48),turns:[...t.turns,{...result,prompt,mode:configWith(s.patch).prompt_mode}]}:t)}));}catch{ /* run reports the cause */ }},
 stop:()=>{
  if(!get().busy) return
  if(activeAction==='generate'&&worker) {
   set({message:'Stopping after current inference step'})
   worker.postMessage({id:request,action:'cancel'})
   return
  }
  if(!controller) return
  set({state:'cancelled',message:'Stopping',loadedModel:null,loadedPrecision:null})
  destroy()
 },
 unload:()=>{
  if(get().busy) return
  destroy()
  pendingArtifacts=null
  set({state:'not_loaded',message:'No model loaded',loadedModel:null,loadedPrecision:null,loadMs:null,error:'',diagnostics:'',storageNotice:''})
 },
 clearCache:async()=>{
  if(get().busy) return
  get().unload()
  cacheRevision++
  set({busy:true,cached:[]})
  try {
   await optionalStorage(()=>globalThis.caches.delete(cacheName),false,e=>set({
    storageNotice:'Browser storage is unavailable. The saved model cache could not be checked or cleared.',
    diagnostics:diagnostic(e)
   }))
  } finally {set({busy:false})}
 },
 inspect:async(p,c,h)=>{if(get().busy||!loaded)throw Error('Load a model before inspecting tokens');return rpc('inspect',{prompt:p,patch:c,history:h})}
}))
export function statusOf(m:Model,s:Store){const p=s.precisions[m.model_id]||'fp32',key=variantKey(m.model_id,p);if(s.loadedModel===m.model_id&&s.loadedPrecision===p)return 'Loaded';if(s.cached.includes(key))return 'Cached (reverify on load)';if(s.assets[key])return 'Private export attached';if(s.catalog.some(x=>recordKey(x)===key))return s.catalog.find(x=>recordKey(x)===key)?.private?'Private export available':'Available to download';return m.source_status==='available'?'Local reference only':'Unavailable'}
