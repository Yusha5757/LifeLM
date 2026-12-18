export type Config=Record<string,any>;
export const supported:Set<string>;export const defaults:Readonly<Config>;
export function validateField(k:string,v:any):any;
export function configWith(patch?:Config):Config;
export function changedConfig(c:Config):Config;
export function importConfig(s:string):Config;
export function inactive(k:string,c:Config):string|null;
export function packPrompt(tok:any,input:string,c:Config,history?:any[]):{ids:number[];text:string;truncated:boolean;dropped:number;budget:number};
