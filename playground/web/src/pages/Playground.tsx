import {useEffect,useState} from 'react'
import {useModelsStore} from '../hooks/useModelsStore'
import {useConfigStore} from '../hooks/useConfigStore'
import {useLocalRun} from '../hooks/useLocalRun'
import {editableConfig} from '../runtime/events.mjs'
import {calculateExact} from '../runtime/calculator.mjs'
import {PromptBox} from '../components/PromptBox'
import {ModelSelector} from '../components/ModelSelector'
import {ConfigPanel} from '../components/ConfigPanel'
import {ConversationHistory} from '../components/ConversationHistory'
import {DiagnosticsView} from '../components/DiagnosticsView'
import {RunStatus} from '../components/RunStatus'
export function Playground(){
 const {models,loadModels}=useModelsStore();const {config,exposure,updateConfig,resetConfig,exportConfig,importConfig,preset,setPreset,presets}=useConfigStore();
 const {views,running,error,setError,run,stop,appendCalculation}=useLocalRun();const view=views.a;
 const [model,setModel]=useState('final'),[input,setInput]=useState(''),[advanced,setAdvanced]=useState(false),[diagnostics,setDiagnostics]=useState(false),[calculator,setCalculator]=useState(false);
 useEffect(()=>{void loadModels()},[loadModels]);
 const submit=(text:string)=>{if(!text.trim()||running)return;setError(null);if(calculator){try{appendCalculation(text,calculateExact(text).text);setInput('')}catch(e){setError(e instanceof Error?e.message:'Invalid calculation')}return;}
 if(!models.some(m=>m.model_id===model&&m.status==='available')){setError('Selected model unavailable in this environment');return;}
 void run([{pane_id:'a',model_id:model,preset:preset??undefined,config:editableConfig(config,exposure),input:text,history:view.history}]);};
 const onExport=()=>{const url=URL.createObjectURL(new Blob([exportConfig()],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download='lifelm-config.json';a.click();URL.revokeObjectURL(url)};
 const onImport=async(e:React.ChangeEvent<HTMLInputElement>)=>{const f=e.target.files?.[0];if(!f)return;try{if(f.size>65536)throw Error('Config file too large');importConfig(JSON.parse(await f.text()))}catch(err){setError(err instanceof Error?err.message:'Invalid config')}finally{e.target.value=''}};
 return <div className="playground-page"><div className="playground-grid"><div className="playground-left">
 <label><input type="checkbox" checked={calculator} onChange={e=>setCalculator(e.target.checked)} disabled={running}/> Deterministic calculator (no model call)</label>
 {calculator&&<p>Arithmetic expressions only: +, −, ×, ÷, powers, parentheses, percent and integer modulo. Unsupported input is rejected.</p>}
 <ConversationHistory history={view.history} streamingText={view.text} isRunning={running} streamingProvenance={view.provenance}/>
 <PromptBox value={input} onChange={setInput} onSubmit={submit} onStop={()=>void stop()} isRunning={running} disabled={running} error={error}/>
 </div><aside className="playground-right"><ModelSelector models={models} selectedModel={model} onSelect={setModel} disabled={running}/>
 <ConfigPanel config={config} preset={preset} presets={presets} onConfigChange={(k,v)=>updateConfig({[k]:v})} onPresetChange={setPreset} onReset={resetConfig} onExport={onExport} onImport={onImport} showAdvanced={advanced} onToggleAdvanced={()=>setAdvanced(!advanced)} disabled={running}/>
 {diagnostics&&<DiagnosticsView steps={view.diagnostics} metrics={view.metrics} stopReason={view.stop} provenance={view.provenance}/>}
 </aside></div><RunStatus isRunning={running} metrics={view.metrics} stopReason={view.stop} onToggleDiagnostics={()=>setDiagnostics(!diagnostics)} showDiagnostics={diagnostics}/></div>
}
