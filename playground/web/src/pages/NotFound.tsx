import { Link } from 'react-router-dom'

export function NotFound() {
  return (
    <div className="not-found-page">
      <h1>404</h1>
      <p>Page not found</p>
      <Link to="/playground" className="btn btn-primary">Go to Playground</Link>
    </div>
  )
}