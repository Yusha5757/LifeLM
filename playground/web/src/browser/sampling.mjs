// FP32 greedy controls mirror the Python reference. Sampled runs use a named,
// deterministic browser PRNG, not the torch.multinomial random stream.
export function seeded(seed){let a=seed>>>0;return ()=>{a=(a+0x6D2B79F5)>>>0;let t=a;t=Math.imul(t^(t>>>15),t|1);t^=t+Math.imul(t^(t>>>7),t|61);return ((t^(t>>>14))>>>0)/4294967296;};}
export function selectToken(logits,c,prompt,generated,random,forced=null,suppressEarlyEos=false){
 const scores=Float32Array.from(logits);if(!scores.length||scores.some(x=>Number.isNaN(x)||x===Infinity))throw Error('Invalid logits');
 const history=c.repetition_scope==='full_context'?[...prompt,...generated]:generated,counts=new Map();for(const id of history.slice(-c.repetition_window)){if(id!==0)counts.set(id,(counts.get(id)||0)+1);}
 for(const [id,n] of counts){if(!Number.isFinite(scores[id]))continue;const s=scores[id];scores[id]=s>=0?s/c.repetition_penalty:s*c.repetition_penalty;scores[id]-=c.frequency_penalty*n;scores[id]-=c.presence_penalty;}
 const n=c.no_repeat_ngram_size;if(n>0&&history.length>=n){const prefix=n===1?[]:history.slice(-(n-1));for(let i=0;i+n<=history.length;i++)if(prefix.every((x,j)=>x===history[i+j])&&history[i+n-1]!==0)scores[history[i+n-1]]=-Infinity;}
 for(const [id,b] of Object.entries(c.logit_bias||{}))if(Number.isFinite(scores[id]))scores[id]+=b;
 for(const id of c.banned_tokens||[])scores[id]=-Infinity;
 if(c.allowed_tokens){const a=new Set(c.allowed_tokens);for(let i=0;i<scores.length;i++)if(!a.has(i))scores[i]=-Infinity;}
 if(Number.isFinite(scores[0]))scores[0]+=c.eos_logit_bias;
 if(generated.length<c.min_new_tokens||(suppressEarlyEos&&scores.filter(Number.isFinite).length>1))scores[0]=-Infinity;
 if(forced!==null){if(!Number.isFinite(scores[forced]))throw Error('Forced token violates active constraints');scores.fill(-Infinity);scores[forced]=0;}
 let best=-1,max=-Infinity;for(let i=0;i<scores.length;i++)if(scores[i]>max){best=i;max=scores[i];}if(best<0||!Number.isFinite(max)||scores.some(x=>Number.isNaN(x)||x===Infinity))throw Error('No eligible token');
 if(c.temperature===0)return {id:best,probability:1,top:[{id:best,p:1}],entropy:0};
 let entries=Array.from(scores,(x,id)=>({id,p:Math.exp((x-max)/c.temperature)})).filter(x=>x.p>0);const norm=()=>{const sum=entries.reduce((s,x)=>s+x.p,0);if(!sum)throw Error('No sampling candidates');for(const e of entries)e.p/=sum;};const order=()=>entries.sort((a,b)=>b.p-a.p||a.id-b.id);norm();order();
 if(c.epsilon>0){entries=entries.filter((e,i)=>i===0||e.p>=c.epsilon);norm();}
 const entropy=()=>-entries.reduce((s,e)=>s+e.p*Math.log(e.p),0);
 if(c.eta>0){const cut=Math.min(c.eta,Math.sqrt(c.eta)*Math.exp(-entropy()),entries[0].p);entries=entries.filter(e=>e.p>=cut);norm();}
 if(c.min_p>0){const cut=entries[0].p*c.min_p;entries=entries.filter(e=>e.p>=cut);norm();}
 if(c.typical_p<1){const h=entropy();entries.sort((a,b)=>Math.abs(-Math.log(a.p)-h)-Math.abs(-Math.log(b.p)-h)||a.id-b.id);let sum=0;entries=entries.filter(e=>{const keep=sum<c.typical_p;sum+=e.p;return keep;});norm();order();}
 if(c.top_k!==null){entries=entries.slice(0,c.top_k);norm();}
 if(c.top_p<1){let sum=0;entries=entries.filter((e,i)=>{const keep=i===0||sum<c.top_p;sum+=e.p;return keep;});norm();}
 let u=random(),chosen=entries[entries.length-1];for(const e of entries){u-=e.p;if(u<0){chosen=e;break;}}
 return {id:chosen.id,probability:chosen.p,top:entries.slice(0,c.collect_top_k||1),entropy:entropy()};
}
export function stopping(ids,text,c){
 if(c.custom_stop_tokens.includes(ids.at(-1)))return {reason:'stop_token',text};
 const stops=[...c.custom_stop_strings];if(c.role_delimiter_stopping){const m=/(?:^|\r?\n)[ \t]*(?:User|Assistant|Question):/i.exec(text);if(m)stops.push(m[0]);}
 let end=Infinity;for(const s of stops){const i=text.indexOf(s);if(i>=0)end=Math.min(i,end);}if(end!==Infinity)return {reason:'stop_sequence',text:c.stop_string_display==='trim'?text.slice(0,end):text};
 if(c.repetition_guard){for(let n=c.short_cycle_detection?1:8;n<=32;n++){const count=n<8?(n===1?5:4):c.repetition_threshold;if(ids.length<n*count)continue;const tail=ids.slice(-n*count);if(tail.every((v,i)=>v===tail[i%n]))return {reason:'repetition',text};}if(c.sentence_repetition_threshold){const seen=new Map();for(const s of text.match(/[^.!?\n]+[.!?]/g)||[]){const k=s.toLowerCase().trim().replace(/\s+/g,' ');if(k.split(' ').length>=3){seen.set(k,(seen.get(k)||0)+1);if(seen.get(k)>=c.sentence_repetition_threshold)return {reason:'repetition',text};}}}}
 if(c.soft_stop_tokens!==null&&ids.length>=c.soft_stop_tokens&&ids.length<c.max_new_tokens&&/[.!?]\s*$/.test(text)&&/[\p{L}\p{N}]/u.test(text))return {reason:'sentence_boundary',text};return {reason:null,text};
}
