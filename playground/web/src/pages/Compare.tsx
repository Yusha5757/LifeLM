import {useEffect,useState} from 'react'
import {useModelsStore} from '../hooks/useModelsStore'
import {useConfigStore} from '../hooks/useConfigStore'
import {useLocalRun} from '../hooks/useLocalRun'
import {editableConfig} from '../runtime/events.mjs'
import {PromptBox} from '../components/PromptBox'
import {ModelSelector} from '../components/ModelSelector'
import {ConversationHistory} from '../components/ConversationHistory'
import {DiagnosticsView} from '../components/DiagnosticsView'
import {ConfigPanel} from '../components/ConfigPanel'
const ids=['a','b'] as const;
export function Compare(){
 const {models,loadModels}=useModelsStore();const {config,exposure,presets}=useConfigStore();const {views,running,error,setError,run,stop}=useLocalRun();
 const [selected,setSelected]=useState({a:'final',b:'base'}),[input,setInput]=useState({a:'',b:''}),[linked,setLinked]=useState(true),[shared,setShared]=useState(true),[overrides,setOverrides]=useState<Record<'a'|'b',Record<string,unknown>>>({a:{},b:{}}),[advanced,setAdvanced]=useState(false);
 useEffect(()=>{void loadModels()},[loadModels]);
 const effective=(id:'a'|'b')=>({...config,...overrides[linked?'a':id]});
 const submit=()=>{if(running)return;const panes=ids.map(id=>({pane_id:id,model_id:selected[id],config:editableConfig(effective(id),exposure),input:input[shared?'a':id],history:views[id].history}));if(panes.some(p=>!p.input.trim()||!models.some(m=>m.model_id===p.model_id&&m.status==='available'))){setError('Both panes need an available model and a prompt');return;}void run(panes)};
 const patch=(id:'a'|'b',values:Record<string,unknown>)=>setOverrides(v=>({...v,[linked?'a':id]:{...v[linked?'a':id],...values}}));
 const reset=(id:'a'|'b')=>setOverrides(v=>({...v,[linked?'a':id]:{}}));
 return <div className="compare-page"><h1>Model Comparison</h1><div className="compare-toggles"><label><input type="checkbox" checked={linked} onChange={e=>setLinked(e.target.checked)} disabled={running}/> Linked settings</label><label><input type="checkbox" checked={shared} onChange={e=>setShared(e.target.checked)} disabled={running}/> Shared prompt</label></div>
 <div className="compare-grid">{ids.map(id=><section key={id} className="compare-pane"><h2>Pane {id.toUpperCase()}</h2><ModelSelector models={models} selectedModel={selected[id]} onSelect={v=>setSelected(s=>({...s,[id]:v}))} disabled={running}/>
 <ConversationHistory history={views[id].history} streamingText={views[id].text} isRunning={running} streamingProvenance={views[id].provenance}/>
 <PromptBox value={input[shared?'a':id]} onChange={v=>setInput(s=>({...s,[shared?'a':id]:v}))} onSubmit={submit} onStop={()=>void stop()} isRunning={running} disabled={running} error={error}/>
 <ConfigPanel config={effective(id)} preset={null} presets={presets} onConfigChange={(k,v)=>patch(id,{[k]:v})} onPresetChange={p=>p&&patch(id,presets[p]?.resolved??{})} onReset={()=>reset(id)} onExport={()=>{const u=URL.createObjectURL(new Blob([JSON.stringify({format:'lifelm-config/1',config:editableConfig(effective(id),exposure)},null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=u;a.download=`lifelm-pane-${id}.json`;a.click();URL.revokeObjectURL(u)}} onImport={async e=>{const f=e.target.files?.[0];if(!f)return;try{if(f.size>65536)throw Error('Config file too large');const data=JSON.parse(await f.text());if(data.format!=='lifelm-config/1'||!data.config||typeof data.config!=='object'||Array.isArray(data.config))throw Error('Invalid config');patch(id,editableConfig(data.config,exposure))}catch(err){setError(err instanceof Error?err.message:'Invalid config')}finally{e.target.value=''}}} showAdvanced={advanced} onToggleAdvanced={()=>setAdvanced(!advanced)} disabled={running}/>
 <DiagnosticsView steps={views[id].diagnostics} metrics={views[id].metrics} stopReason={views[id].stop} provenance={views[id].provenance}/></section>)}</div></div>
}
