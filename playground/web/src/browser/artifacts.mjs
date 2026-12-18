import {precisionOf,recordKey} from './precision.mjs';
// The approved catalog is deployment-owned data, not user-entered URLs.
export function immutableHF(url){try{const u=new URL(url);return u.protocol==='https:'&&u.hostname==='huggingface.co'&&!u.port&&!u.username&&!u.password&&!u.search&&!u.hash&&/^\/[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+\/resolve\/[a-f0-9]{40}\/[A-Za-z0-9_.-]+(?:\/[A-Za-z0-9_.-]+)*$/.test(u.pathname)&&!u.pathname.split('/').some(x=>x==='.'||x==='..');}catch{return false;}}
export function privateArtifact(url){return typeof url==='string'&&/^\/private-artifacts\/[a-z0-9_]+(?:\/(?:fp16|int8|int4))?\/(manifest\.private\.json|model\.onnx(?:\.data)?|tokenizer\.json)$/.test(url)}
function localManifest(url) {
 return typeof url==='string'&&/^\/browser-manifests\/[a-z0-9_]+\/(?:fp32|fp16|int8|int4)\.json$/.test(url);
}
export function validateRecord(r,limit){if(!r||!Number.isSafeInteger(r.bytes)||r.bytes<1||r.bytes>limit||!/^[a-f0-9]{64}$/.test(r.sha256))throw Error('Invalid artifact record');return r;}
export const artifactParts = [
 ['manifest', 2_000_000], ['graph', 25_000_000], ['weights', 500_000_000], ['tokenizer', 4_000_000]
];
const attempts = 3;
const transientStatus = new Set([408, 429, 500, 502, 503, 504]);

export class DownloadError extends Error {
 constructor(message, {cause, retryAfter = 0, retryable = true} = {}) {
  super(message, {cause});
  this.name = 'DownloadError';
  this.retryAfter = retryAfter;
  this.retryable = retryable;
 }
}

function wait(ms, signal) {
 return new Promise((resolve, reject) => {
  signal?.throwIfAborted();
  const abort = () => {
   clearTimeout(timer);
   reject(signal.reason);
  };
  const timer = setTimeout(() => {
   signal?.removeEventListener('abort', abort);
   resolve();
  }, ms);
  signal?.addEventListener('abort', abort, {once: true});
 });
}

function retryAfter(response) {
 const value = response.headers.get('Retry-After');
 if (!value) return 0;
 if (/^\d+$/.test(value)) return Number(value) * 1000;
 return Math.max(0, Date.parse(value) - Date.now()) || 0;
}

async function download(key, record, {signal, fetcher, allowPrivate, bundled, onProgress}) {
 const connection = new AbortController();
 let idleTimer;
 const resetIdleTimer = () => {
  clearTimeout(idleTimer);
  idleTimer = setTimeout(() => connection.abort(new DownloadError('Model host stopped responding')), 45_000);
 };
 const abort = () => connection.abort(signal.reason);
 signal?.throwIfAborted();
 signal?.addEventListener('abort', abort, {once: true});
 resetIdleTimer();
 try {
  return await readResponse(key, record, {signal: connection.signal, fetcher, allowPrivate, bundled, onProgress, resetIdleTimer});
 } finally {
  clearTimeout(idleTimer);
  signal?.removeEventListener('abort', abort);
 }
}

async function readResponse(key, record, {signal, fetcher, allowPrivate, bundled, onProgress, resetIdleTimer}) {
 let response;
 try {
  response = await fetcher(key, {signal, credentials: 'omit', referrerPolicy: 'no-referrer', cache: 'no-store'});
 } catch (cause) {
  signal?.throwIfAborted();
  if (cause?.name === 'AbortError') throw cause;
  throw new DownloadError('Model host request failed', {cause});
 }
 if ((bundled || allowPrivate) && response.url && response.url !== key.url) {
  void response.body?.cancel().catch(() => {});
  throw Error(bundled ? 'Manifest redirected' : 'Private artifact redirected');
 }
 if (response.url && !allowPrivate && !bundled) {
  const u = new URL(response.url);
  if (u.protocol !== 'https:' || !(u.hostname === 'huggingface.co' || u.hostname.endsWith('.huggingface.co') || u.hostname.endsWith('.hf.co')) || u.username || u.password || u.port) {
   void response.body?.cancel().catch(() => {});
   throw Error('Artifact redirected outside approved hosts');
  }
 }
 if (!response.ok) {
  void response.body?.cancel().catch(() => {});
  throw new DownloadError(`Artifact download failed (HTTP ${response.status})`, {
   retryable: transientStatus.has(response.status), retryAfter: retryAfter(response)
  });
 }
 if (!response.body) throw Error('Artifact response has no body');
 const reader = response.body.getReader();
 const parts = [];
 let received = 0;
 try {
  while (true) {
   let chunk;
   try {
    signal?.throwIfAborted();
    chunk = await reader.read();
   } catch (cause) {
    signal?.throwIfAborted();
    if (cause?.name === 'AbortError') throw cause;
    throw new DownloadError('Model response stream interrupted', {cause});
   }
   if (chunk.done) break;
   resetIdleTimer();
   received += chunk.value.byteLength;
   if (received > record.bytes) throw Error('Download exceeds declared size');
   parts.push(chunk.value);
   onProgress(received);
  }
 } finally {
  void reader.cancel().catch(() => {});
  reader.releaseLock();
 }
 return new Blob(parts);
}

function abortable(operation, signal) {
 if (!signal) return operation();
 signal.throwIfAborted();
 return new Promise((resolve, reject) => {
  const abort = () => reject(signal.reason);
  signal.addEventListener('abort', abort, {once: true});
  Promise.resolve().then(() => {
   signal.throwIfAborted();
   return operation();
  }).then(resolve, reject).finally(() => signal.removeEventListener('abort', abort));
 });
}

export async function optionalStorage(operation, fallback, onFailure = () => {}, signal) {
 try {
  return await abortable(operation, signal);
 } catch (error) {
  signal?.throwIfAborted();
  onFailure(error);
  return fallback;
 }
}

export async function fetchVerified(record, limit, {
 signal, onProgress = () => {}, onVerifying = () => {}, onRetry = () => {},
 fetcher = fetch, cache = null, allowPrivate = false, allowManifest = false,
 onCacheFailure = () => {}, retryBaseMs = 350
} = {}) {
 validateRecord(record, limit);
 const bundled = allowManifest && localManifest(record.url);
 const localPrivate = allowPrivate && privateArtifact(record.url);
 if (!immutableHF(record.url) && !bundled && !localPrivate) throw Error('Unapproved artifact origin or revision');
 const key = new Request(bundled || localPrivate ? new URL(record.url, globalThis.location.origin) : record.url, {credentials: 'omit'});
 async function verify(blob) {
  signal?.throwIfAborted();
  onVerifying();
  if (blob.size !== record.bytes) throw Error('Artifact size mismatch');
  const digest = await abortable(async () => {
   const bytes = await blob.arrayBuffer();
   signal?.throwIfAborted();
   return crypto.subtle.digest('SHA-256', bytes);
  }, signal);
  signal?.throwIfAborted();
  const hex = Array.from(new Uint8Array(digest), x => x.toString(16).padStart(2, '0')).join('');
  if (hex !== record.sha256) throw Error('Artifact SHA-256 mismatch');
  return blob;
 }

 signal?.throwIfAborted();
 const old = cache && await optionalStorage(() => cache.match(key), null, onCacheFailure, signal);
 signal?.throwIfAborted();
 if (old) {
  try {
   const contents = await optionalStorage(() => old.blob(), null, onCacheFailure, signal);
   if (contents) return await verify(contents);
  } catch {
   signal?.throwIfAborted();
  }
  await optionalStorage(() => cache.delete(key), false, onCacheFailure, signal);
 }

 let downloaded;
 for (let attempt = 1; ; attempt++) {
  onProgress(0);
  try {
   downloaded = await download(key, record, {signal, fetcher, allowPrivate: localPrivate, bundled, onProgress});
   break;
  } catch (error) {
   if (!(error instanceof DownloadError) || !error.retryable || attempt >= attempts || error.retryAfter > 5000) throw error;
   signal?.throwIfAborted();
   onRetry(attempt + 1, attempts);
   await wait(Math.max(retryBaseMs * 2 ** (attempt - 1), error.retryAfter), signal);
  }
 }

 const blob = await verify(downloaded);
 if (cache) await optionalStorage(() => cache.put(key, new Response(blob)), undefined, onCacheFailure, signal);
 signal?.throwIfAborted();
 return blob;
}
export function validateCatalog(c,allowPrivate=false){if(c?.format!=='lifelm-browser-catalog/1'||!Array.isArray(c.models)||c.models.length>68)throw Error('Invalid catalog');const seen=new Set();for(const m of c.models){const p=precisionOf(m),key=recordKey(m);if(seen.has(key)||!/^[a-z0-9_]+$/.test(m.model_id)||!/^[a-f0-9]{64}$/.test(m.checkpoint_sha256)||!/^[a-f0-9]{64}$/.test(m.tokenizer_sha256))throw Error('Invalid catalog identity');if(m.private===true&&!allowPrivate)throw Error('Private catalog record rejected');seen.add(key);for(const [k,cap] of [['manifest',2_000_000],['graph',25_000_000],['weights',500_000_000],['tokenizer',4_000_000]]){validateRecord(m[k],cap);if(!immutableHF(m[k].url)&&!(k==='manifest'&&localManifest(m[k].url)&&m[k].url===`/browser-manifests/${m.model_id}/${p}.json`)&&!(allowPrivate&&m.private===true&&privateArtifact(m[k].url)&&m[k].url===`/private-artifacts/${m.model_id}/${p==='fp32'?'':p+'/'}${({manifest:'manifest.private.json',graph:'model.onnx',weights:'model.onnx.data',tokenizer:'tokenizer.json'})[k]}`))throw Error('Invalid catalog URL');}}return c;}
