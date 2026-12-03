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

function NotFound() {
  return <EmptyState title="Page not found" action={<Link className="btn btn-primary" to="/">Back to overview</Link>}>This address does not match any workspace.</EmptyState>;
}

export default function App() {
  return (
    <Suspense fallback={<Loading label="Loading workspace" />}>
      <Routes>
        <Route element={<Shell />}>
          <Route index element={<Overview />} />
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
