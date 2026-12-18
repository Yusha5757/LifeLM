export function replaceCodepoints(previous: string, offset: number, text: string): string
export function editableConfig(config: Record<string,unknown>, exposure: Record<string,unknown>): Record<string,unknown>
export type WireEvent = {event:string;data:Record<string,any>}
export function parseFrame(frame:string): WireEvent|null
export function readEvents(response:Response, onEvent:(event:WireEvent)=>void):Promise<void>
