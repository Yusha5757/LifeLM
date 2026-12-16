import React from 'react'
import ReactDOM from 'react-dom/client'
import { BrowserRouter } from 'react-router-dom'
import { App } from './App'
import './styles/tokens.css'

// Check for static-only mode
const isStaticOnly = import.meta.env.VITE_STATIC_ONLY === 'true'
const isMock = import.meta.env.VITE_MOCK === 'true'

if (isStaticOnly) {
  console.warn('[LifeLM] Static-only mode: Live inference unavailable')
}

if (isMock) {
  console.warn('[LifeLM] Mock mode enabled - synthetic data only')
}

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <BrowserRouter>
      <App />
    </BrowserRouter>
  </React.StrictMode>
)