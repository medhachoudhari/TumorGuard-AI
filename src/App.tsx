import { lazy, Suspense } from 'react';
import { Route, Routes } from 'react-router-dom';
import { Shell } from './components/Shell';
import { EmptyState, Loading } from './components/ui';
import { Link } from 'react-router-dom';
import Overview from './pages/Overview';
import Cases from './pages/Cases';
import NewAnalysis from './pages/NewAnalysis';
import GeometryLab from './pages/GeometryLab';
import SignalLab from './pages/SignalLab';
import Reports from './pages/Reports';
import Research from './pages/Research';
import SettingsPage from './pages/Settings';

// Niivue is large; load it only when a viewer page is opened.
const Viewer = lazy(() => import('./pages/Viewer'));
const UncertaintyLab = lazy(() => import('./pages/UncertaintyLab'));
// Public landing page at '/': outside the app shell and lazy, so three.js and its assets never enter the app bundle.
const LandingPage = lazy(() => import('./pages/LandingPage'));

function NotFound() {
  return <EmptyState title="Page not found" action={<Link className="btn btn-primary" to="/app">Back to overview</Link>}>This address does not match any workspace.</EmptyState>;
}

export default function App() {
  return (
    <Suspense fallback={<Loading label="Loading workspace" />}>
      <Routes>
        <Route index element={<Suspense fallback={<div style={{ minHeight: '100vh', background: '#04070c' }} />}><LandingPage /></Suspense>} />
        <Route element={<Shell />}>
          <Route path="app" element={<Overview />} />
          <Route path="cases" element={<Cases />} />
          <Route path="analysis/new" element={<NewAnalysis />} />
          <Route path="viewer" element={<Viewer />} />
          <Route path="geometry" element={<GeometryLab />} />
          <Route path="signal" element={<SignalLab />} />
          <Route path="uncertainty" element={<UncertaintyLab />} />
          <Route path="reports" element={<Reports />} />
          <Route path="research" element={<Research />} />
          <Route path="settings" element={<SettingsPage />} />
          <Route path="*" element={<NotFound />} />
        </Route>
      </Routes>
    </Suspense>
  );
}
