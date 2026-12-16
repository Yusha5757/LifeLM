import { Routes, Route, Navigate } from 'react-router-dom'
import { Layout } from './components/Layout'
import { Playground } from './pages/Playground'
import { Compare } from './pages/Compare'
import { Models } from './pages/Models'
import { About } from './pages/About'
import { Research } from './pages/Research'
import { NotFound } from './pages/NotFound'

export function App() {
  return (
    <Routes>
      <Route path="/" element={<Layout />}>
        <Route index element={<Navigate to="/playground" replace />} />
        <Route path="playground" element={<Playground />} />
        <Route path="compare" element={<Compare />} />
        <Route path="models" element={<Models />} />
        <Route path="research/*" element={<Research />} />
        <Route path="about" element={<About />} />
        <Route path="*" element={<NotFound />} />
      </Route>
    </Routes>
  )
}