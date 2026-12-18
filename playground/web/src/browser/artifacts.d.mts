export const artifactParts: ReadonlyArray<readonly ['manifest'|'graph'|'weights'|'tokenizer', number]>;
export class DownloadError extends Error {
  cause?: unknown;
  retryable: boolean;
  retryAfter: number;
}
export function immutableHF(s:string):boolean;
export function validateRecord(r:any,limit:number):any;
export function optionalStorage<T>(operation:()=>Promise<T>,fallback:T,onFailure?:(error:unknown)=>void,signal?:AbortSignal):Promise<T>;
export function fetchVerified(r:any,limit:number,options?:{
  signal?:AbortSignal;
  onProgress?:(n:number)=>void;
  onVerifying?:()=>void;
  onRetry?:(attempt:number,total:number)=>void;
  cache?:Cache|null;
  fetcher?:typeof fetch;
  allowPrivate?:boolean;
  allowManifest?:boolean;
  onCacheFailure?:(error:unknown)=>void;
  retryBaseMs?:number;
}):Promise<Blob>;
export function validateCatalog(c:any,allowPrivate?:boolean):any;
