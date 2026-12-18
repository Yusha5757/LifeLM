import { Outlet, NavLink, useLocation } from 'react-router-dom'
import { useEffect } from 'react'
import { useMetaStore } from '../hooks/useMetaStore'
import { useConfigStore } from '../hooks/useConfigStore'
import { useRunStore } from '../hooks/useRunStore'
import { QueueIndicator } from './QueueIndicator'
import { Disclaimer } from './Disclaimer'

export function Layout() {
  const location = useLocation()
  const { meta, fetchMeta } = useMetaStore()

  useEffect(() => {
    void fetchMeta()
    const c=useConfigStore.getState();void Promise.all([c.loadDefaults(),c.loadPresets(),c.loadExposure(),c.loadLimits()])
    void useRunStore.getState().fetchQueue()
    const timer=setInterval(()=>void useRunStore.getState().fetchQueue(),3000)
    return ()=>clearInterval(timer)
  }, [fetchMeta])

  const navItems = [
    { path: '/playground', label: 'Playground' },
    { path: '/compare', label: 'Compare' },
    { path: '/models', label: 'Models' },
    { path: '/research', label: 'Research' },
    { path: '/about', label: 'About' },
  ]

  return (
    <div className="layout">
      <a href="#main-content" className="skip-link">Skip to content</a>
      <header className="topbar" role="banner">
        <div className="topbar-inner">
          <NavLink to="/playground" className="brand" aria-label="LifeLM Playground Home">
            <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
              <path d="M12 2L2 7l10 5 10-5-10-5zM2 17l10 5 10-5M2 12l10 5 10-5" />
            </svg>
            <span>LifeLM Playground</span>
          </NavLink>

          <nav className="nav" role="navigation" aria-label="Main navigation">
            {navItems.map(item => (
              <NavLink
                key={item.path}
                to={item.path}
                className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}
                aria-current={location.pathname === item.path ? 'page' : undefined}
              >
                {item.label}
              </NavLink>
            ))}
          </nav>

          <div className="topbar-right">
            <QueueIndicator />
            {meta && (
              <div className="version-badge" title={`Contract: ${meta.contract_version}, App: ${meta.app_version}`}>
                v{meta.app_version?.split('.').slice(0, 2).join('.') || '0.2'}
              </div>
            )}
          </div>
        </div>

        {meta?.maintenance && (
          <div className="maintenance-banner" role="alert" aria-live="polite">
            ⚠ Service under maintenance — some features may be unavailable
          </div>
        )}
      </header>

      <main className="main-content" role="main" id="main-content">
        <Disclaimer />
        <Outlet />
      </main>

      <footer className="footer" role="contentinfo">
        <div className="footer-inner">
          <p>LifeLM Research Playground v{meta?.app_version || '0.2.0'} • Contract {meta?.contract_version || '1.0.0'}</p>
          <p className="footer-links">
            <span>Publication links pending approval</span>
            <span aria-hidden="true">·</span>
            <a href="/about#privacy">Privacy</a>
            <span aria-hidden="true">·</span>
            <a href="/about#security">Security</a>
          </p>
        </div>
      </footer>
    </div>
  )
}