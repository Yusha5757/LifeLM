import React from 'react'
import ReactDOM from 'react-dom/client'
import { BrowserRouter } from 'react-router-dom'
import './styles/tokens.css'

// Browser product by default; the historical FastAPI UI requires explicit local opt-out.
async function boot(){
  const Component = import.meta.env.VITE_BROWSER_APP === 'false' ? (await import('./App')).App : (await import('./browser/BrowserApp')).BrowserApp
  ReactDOM.createRoot(document.getElementById('root')!).render(<React.StrictMode><BrowserRouter><Component/></BrowserRouter></React.StrictMode>)
}
void boot()
