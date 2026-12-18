export type Precision='fp32'|'fp16'|'int8'|'int4';
export const precisions:readonly Precision[];
export function precisionOf(record:any):Precision;
export function variantKey(id:string,p?:Precision):string;
export function recordKey(record:any):string;
export function availableVariant(s:{assets:Record<string,unknown>;catalog:any[]},id:string,p?:Precision):boolean;
export function validatePrecisionManifest(manifest:any):Precision;
