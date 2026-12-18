// The local reference API emits named SSE events with a flat JSON payload.
export function replaceCodepoints(previous, offset, text) {
  const chars = Array.from(previous);
  if (!Number.isInteger(offset) || offset < 0 || offset > chars.length || typeof text !== 'string') throw Error('Invalid text replacement');
  return chars.slice(0, offset).join('') + text;
}
export function editableConfig(config, exposure) {
  return Object.fromEntries(Object.entries(config).filter(([k]) => ['basic','advanced','experimental'].includes(exposure[k]?.class)));
}
export function parseFrame(frame) {
  let event='message', id='', data=[];
  for (const line of frame.split(/\r?\n/)) {
    if(line.startsWith(':')) continue;
    const i=line.indexOf(':'); const key=i<0?line:line.slice(0,i); const val=i<0?'':line.slice(i+1).replace(/^ /,'');
    if(key==='event')event=val;else if(key==='id')id=val;else if(key==='data')data.push(val);
  }
  if(!data.length)return null;
  const payload=JSON.parse(data.join('\n'));
  if(!Number.isSafeInteger(payload.seq)||payload.seq<1||String(payload.seq)!==id)throw Error('Invalid SSE sequence');
  return {event,data:payload};
}
export async function readEvents(response, onEvent) {
  if(!response.ok||!response.body||!response.headers.get('content-type')?.includes('text/event-stream'))throw Error(`Event stream unavailable (${response.status})`);
  const reader=response.body.getReader(), decoder=new TextDecoder();let buffer='';
  try {
    while(true){const {value,done}=await reader.read();if(done)break;buffer+=decoder.decode(value,{stream:true});
      let m;while((m=/\r?\n\r?\n/.exec(buffer))){const frame=buffer.slice(0,m.index);buffer=buffer.slice(m.index+m[0].length);const event=parseFrame(frame);if(event)onEvent(event);}
      if(buffer.length>1_000_000)throw Error('Event too large');
    }
    buffer+=decoder.decode();if(buffer.trim())throw Error('Truncated event stream');
  } finally {await reader.cancel().catch(()=>{});reader.releaseLock();}
}
