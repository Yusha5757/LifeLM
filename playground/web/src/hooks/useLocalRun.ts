import {useEffect,useRef,useState} from 'react'
import {useRunStore} from './useRunStore'
import {readEvents,replaceCodepoints} from '../runtime/events.mjs'
export type Turn={role:'user'|'assistant';text:string;provenance?:string}
export type Pane={pane_id:'a'|'b';model_id:string;preset?:string;config:Record<string,unknown>;input:string;history:Turn[]}
export type PaneView={history:Turn[];text:string;provenance:string;metrics:Record<string,any>|null;stop:string|null;diagnostics:Record<string,any>[]}
export function emptyPane():PaneView{return {history:[],text:'',provenance:'native',metrics:null,stop:null,diagnostics:[]}}
export function boundedHistory(history:Turn[]):Turn[]{const out=history.slice(-6);while(out.reduce((n,t)=>n+Array.from(t.text).length,0)>4000||out.some(t=>Array.from(t.text).length>2000))out.splice(0,2);return out}
export function useLocalRun(){
 const [views,setViews]=useState({a:emptyPane(),b:emptyPane()});const [running,setRunning]=useState(false);const [error,setError]=useState<string|null>(null);
 const active=useRef<{controller:AbortController;id?:string;secret?:string;stop?:boolean}|null>(null);
 useEffect(()=>()=>{const r=active.current;if(r){r.controller.abort();if(r.id&&r.secret)void useRunStore.getState().cancelRun(r.id,r.secret).catch(()=>{});active.current=null}},[]);
 const run=async(panes:Pane[])=>{
  if(active.current)return;setError(null);setRunning(true);
  const r:{controller:AbortController;id?:string;secret?:string;stop?:boolean}={controller:new AbortController()};active.current=r;
  const completed=new Set<string>();let seq=0,terminal=false;const inputs=Object.fromEntries(panes.map(p=>[p.pane_id,p.input]));
  const update=(id:'a'|'b',fn:(v:PaneView)=>PaneView)=>{if(active.current===r)setViews(v=>({...v,[id]:fn(v[id])}))};
  for(const p of panes)update(p.pane_id,v=>({...emptyPane(),history:v.history}));
  const finish=(id:'a'|'b',d:Record<string,any>)=>{if(completed.has(id))return;completed.add(id);update(id,v=>({...v,text:'',metrics:{...d.metrics,counts:d.counts},stop:d.stop_reason,provenance:d.provenance||v.provenance,history:[...v.history,{role:'user',text:inputs[id]},{role:'assistant',text:d.final_text,provenance:d.provenance||v.provenance}]}))};
  try{
   const a=await useRunStore.getState().createRun({contract_version:'1.0.0',mode:panes.length===1?'single':'compare',panes:panes.map(p=>({...p,history:boundedHistory(p.history)}))});r.id=a.run_id;r.secret=a.run_secret;
   if(r.stop||active.current!==r)await useRunStore.getState().cancelRun(r.id,r.secret);
   for(let attempt=0;attempt<3&&!terminal;attempt++){
    try{
     const response=await fetch(a.events_url,{signal:r.controller.signal,headers:{'X-Run-Secret':r.secret,'Last-Event-ID':String(seq)}});
     await readEvents(response,({event,data:d})=>{
      if(d.seq<=seq)return;if(d.seq!==seq+1)throw Error('Event sequence gap');seq=d.seq;
      if(['run.completed','run.error','run.cancelled'].includes(event)){terminal=true;if(event==='run.error')setError(d.error?.message||'Run failed');return;}
      const id=d.pane_id;if(id!=='a'&&id!=='b')return;
      if(event==='pane.delta')update(id,v=>({...v,text:replaceCodepoints(v.text,d.replace_from??d.text_offset,d.text),provenance:d.provenance||v.provenance}));
      if(event==='pane.diagnostic')update(id,v=>({...v,diagnostics:[...v.diagnostics,d]}));
      if(event==='pane.completed')finish(id,d);
      if(event==='pane.cancelled')update(id,v=>({...v,text:d.partial_text??v.text,stop:'cancelled'}));
      if(event==='pane.error')setError(d.error?.message||'Generation failed');
     });
    }catch(e){if(r.controller.signal.aborted)throw e;}
    if(!terminal){const snap=await useRunStore.getState().getSnapshot(r.id,r.secret);seq=snap.last_seq;for(const id of ['a','b'] as const){const p=snap.panes[id];if(!p)continue;if(p.state==='completed')finish(id,p);else update(id,v=>({...v,text:p.partial_text??'',stop:p.state==='cancelled'?'cancelled':v.stop}));if(p.error)setError(p.error.message)}terminal=['completed','failed','cancelled'].includes(snap.state);if(snap.state==='failed')setError('Run failed');}
   }
   if(!terminal)throw Error('Connection lost; run could not be confirmed');
  }catch(e){if(active.current===r){setError(e instanceof Error?e.message:'Run failed');if(r.id&&r.secret)await useRunStore.getState().cancelRun(r.id,r.secret).catch(()=>{});}}
  finally{if(active.current===r){active.current=null;setRunning(false);useRunStore.getState().clearCurrentRun();}}
 };
 const stop=async()=>{const r=active.current;if(!r)return;r.stop=true;try{if(r.id&&r.secret)await useRunStore.getState().cancelRun(r.id,r.secret)}catch(e){setError(e instanceof Error?e.message:'Cancellation failed')}};
 const appendCalculation=(input:string,output:string)=>setViews(v=>({...v,a:{...v.a,text:'',stop:'tool_route',provenance:'calculator',metrics:null,diagnostics:[],history:[...v.a.history,{role:'user',text:input},{role:'assistant',text:output,provenance:'calculator'}]}}));
 return {views,running,error,setError,run,stop,appendCalculation};
}
