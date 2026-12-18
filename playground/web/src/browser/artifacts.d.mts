export function immutableHF(s:string):boolean;
export function validateRecord(r:any,limit:number):any;
export function fetchVerified(r:any,limit:number,options?:{signal?:AbortSignal;onProgress?:(n:number)=>void;cache?:Cache|null;fetcher?:typeof fetch;allowPrivate?:boolean;allowManifest?:boolean;onCacheFailure?:()=>void}):Promise<Blob>;
export function validateCatalog(c:any,allowPrivate?:boolean):any;
