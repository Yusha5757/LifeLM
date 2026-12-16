/// <reference types="vite/client" />

interface ImportMetaEnv {
  readonly VITE_STATIC_ONLY: string
  readonly VITE_MOCK: string
}

interface ImportMeta {
  readonly env: ImportMetaEnv
}

declare global {
  interface Window {
    importConfigRef: HTMLInputElement | null
  }
}

declare module 'event-source-polyfill' {
  export class EventSourcePolyfill extends EventSource {
    constructor(url: string | URL, eventSourceInitDict?: EventSourceInit)
  }
}