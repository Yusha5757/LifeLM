import {useId,useRef,useState} from 'react'
import {useConfigStore} from '../hooks/useConfigStore'
interface ConfigPanelProps {
 config:Record<string,unknown>;preset:string|null;presets:Record<string,{label:string}>;onConfigChange:(key:string,value:unknown)=>void;onPresetChange:(id:string|null)=>void;onReset:()=>void;onExport:()=>void;onImport:(e:React.ChangeEvent<HTMLInputElement>)=>void;showAdvanced:boolean;onToggleAdvanced:()=>void;disabled:boolean
}
function JsonField({value,onChange,disabled,id}:{value:unknown;onChange:(v:unknown)=>void;disabled:boolean;id:string}){
 const [draft,setDraft]=useState<string|null>(null),[invalid,setInvalid]=useState(false);
 return <><textarea id={id} value={draft??JSON.stringify(value)} disabled={disabled} aria-invalid={invalid} onChange={e=>{setDraft(e.target.value);setInvalid(false)}} onBlur={()=>{if(draft===null)return;try{const parsed=JSON.parse(draft);onChange(parsed);setDraft(null);setInvalid(false)}catch{setInvalid(true)}}}/>{invalid&&<span role="alert">Invalid JSON; previous value retained.</span>}</>
}
export function ConfigPanel(p:ConfigPanelProps){
 const exposure=useConfigStore(s=>s.exposure);const uid=useId();const file=useRef<HTMLInputElement>(null);
 const rows=Object.entries(exposure).filter(([,v]:[string,any])=>['basic','advanced','experimental','display_only'].includes(v.class));
 const groups=[...new Set(rows.map(([,v]:[string,any])=>v.group??'Other'))];
 return <div className="config-panel"><h2>Configuration</h2><select aria-label="Select preset" value={p.preset??''} disabled={p.disabled} onChange={e=>p.onPresetChange(e.target.value||null)}><option value="">Custom</option>{Object.entries(p.presets).map(([k,v])=><option key={k} value={k}>{v.label}</option>)}</select>
 <div className="config-actions"><button onClick={p.onExport} disabled={p.disabled}>Export</button><button onClick={()=>file.current?.click()} disabled={p.disabled}>Import</button><input ref={file} type="file" accept=".json" hidden onChange={p.onImport}/><button onClick={p.onReset} disabled={p.disabled}>Reset</button></div>
 {!rows.length&&<p>Configuration schema unavailable. Start the local reference API.</p>}
 {groups.map(group=>{const fields=rows.filter(([,v]:[string,any])=>v.group===group&&(p.showAdvanced||['basic','display_only'].includes(v.class)));return fields.length>0&&<fieldset key={group} className="config-group"><legend>{group}</legend>{fields.map(([k,v]:[string,any])=>{
 const id=`${uid}-${k}`,value=Object.prototype.hasOwnProperty.call(p.config,k)?p.config[k]:v.default,disabled=p.disabled||v.class==='display_only';const eq=(a:any)=>a.op==='=='?p.config[a.field]===a.value:p.config[a.field]!==a.value;
 const inert=Boolean(v.inert_when?.all?.length&&v.inert_when.all.every(eq)||v.inert_when?.any?.length&&v.inert_when.any.some(eq));
 let control; if(v.class==='display_only')control=<output id={id}>{JSON.stringify(value)}</output>;
 else if(v.type==='boolean')control=<input id={id} type="checkbox" checked={Boolean(value)} disabled={disabled} onChange={e=>p.onConfigChange(k,e.target.checked)}/>;
 else if(v.type==='enum')control=<select id={id} value={JSON.stringify(value)} disabled={disabled} onChange={e=>p.onConfigChange(k,JSON.parse(e.target.value))}>{(v.default===null?[null,...(v.allowed_values??[])]:v.allowed_values??[]).map((x:unknown)=><option key={JSON.stringify(x)} value={JSON.stringify(x)}>{String(x??'Disabled')}</option>)}</select>;
 else if(v.type==='integer'||v.type==='float')control=<input id={id} type="number" value={typeof value==='number'?value:''} min={v.public_min??undefined} max={v.public_max??undefined} step={v.type==='integer'?1:'any'} disabled={disabled} onChange={e=>{if(e.target.value===''&&v.default===null)p.onConfigChange(k,null);else if(e.target.value!==''&&Number.isFinite(e.target.valueAsNumber)&&(v.type!=='integer'||Number.isSafeInteger(e.target.valueAsNumber)))p.onConfigChange(k,e.target.valueAsNumber)}}/>;
 else if(v.type==='list'||v.type==='dict')control=<JsonField id={id} value={value} onChange={x=>p.onConfigChange(k,x)} disabled={disabled}/>;
 else control=<input id={id} value={String(value??'')} disabled={disabled} onChange={e=>p.onConfigChange(k,e.target.value)}/>;
 return <div className="config-field" key={k}><label htmlFor={id}>{v.label??k}{v.class==='experimental'?' (experimental)':''}</label>{control}<p className="config-help">{v.help??v.description}{inert?' · Currently inert':''}</p></div>;
 })}</fieldset>})}
 <button className="btn btn-link" onClick={p.onToggleAdvanced}>{p.showAdvanced?'Hide advanced':'Show advanced'}</button></div>
}
