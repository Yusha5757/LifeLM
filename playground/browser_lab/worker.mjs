import * as ort from 'onnxruntime-web';
ort.env.wasm.wasmPaths = self.location.origin + '/ort/';
import {runCandidate} from '../web/src/runtime/browser_candidate.mjs';
self.onmessage=async({data})=>{try{const result=await runCandidate({...data,ort,onProgress:message=>self.postMessage({type:'progress',message}),onToken:token=>self.postMessage({type:'token',...token})});self.postMessage({type:'done',result})}catch(e){self.postMessage({type:'error',message:e instanceof Error?e.message:'Browser test failed'})}};
