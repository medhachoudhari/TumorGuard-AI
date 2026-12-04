import { useState } from 'react';
import { Link, NavLink, Outlet, useLocation } from 'react-router-dom';
import { ErrorBoundary } from './ErrorBoundary';
import { Activity, Boxes, ChevronLeft, ChevronRight, FileText, FlaskConical, FolderOpen, Gauge, Layers, LayoutDashboard, PlusCircle, ScanLine, Settings, Waves } from 'lucide-react';
import { useBackend } from '../state/backend';
import { useCases } from '../state/cases';
import { StatusDot, type Tone } from './ui';

const NAV = [
  { to: '/app', label: 'Overview', icon: LayoutDashboard, end: true },
  { to: '/cases', label: 'MRI Cases', icon: FolderOpen },
  { to: '/analysis/new', label: 'New Analysis', icon: PlusCircle },
  { to: '/viewer', label: 'MRI Viewer', icon: ScanLine },
  { to: '/geometry', label: 'Geometry Lab', icon: Boxes },
  { to: '/signal', label: 'Signal Lab', icon: Activity },
  { to: '/uncertainty', label: 'Uncertainty Lab', icon: Waves },
  { to: '/reports', label: 'Audit Reports', icon: FileText },
  { to: '/research', label: 'Research & Evaluation', icon: FlaskConical },
  { to: '/settings', label: 'Settings', icon: Settings },
] as const;

const TITLES: Record<string, string> = Object.fromEntries(NAV.map((n) => [n.to, n.label]));

export function connectionTone(c: ReturnType<typeof useBackend>['connection']): { tone: Tone; label: string } {
  switch (c) {
    case 'connected': return { tone: 'ok', label: 'Backend connected · model loaded' };
    case 'degraded': return { tone: 'warn', label: 'Backend up · model not loaded' };
    case 'disconnected': return { tone: 'bad', label: 'Backend disconnected' };
    default: return { tone: 'idle', label: 'Checking backend…' };
  }
}

export function Shell() {
  const [collapsed, setCollapsed] = useState(false);
  const { connection } = useBackend();
  const { current } = useCases();
  const loc = useLocation();
  const base = '/' + (loc.pathname.split('/')[1] ?? '');
  const title = TITLES[loc.pathname === '/' ? '/' : base] ?? 'TumorGuard';
  const st = connectionTone(connection);
  return (
    <div className={`shell ${collapsed ? 'collapsed' : ''}`}>
      <a className="skip" href="#main">Skip to content</a>
      <aside className="sidebar" aria-label="Primary">
        <Link to="/app" className="brand" aria-label="TumorGuard overview">
          <Layers size={22} aria-hidden /><span className="brand-text"><strong>TumorGuard</strong><small>Prediction audit</small></span>
        </Link>
        <nav>
          {NAV.map(({ to, label, icon: Icon, ...rest }) => (
            <NavLink key={to} to={to} end={'end' in rest} className={({ isActive }) => `nav-item ${isActive ? 'active' : ''}`} title={collapsed ? label : undefined}>
              <Icon size={18} aria-hidden /><span>{label}</span>
            </NavLink>
          ))}
        </nav>
        <div className="sidebar-foot">
          <span className="proto"><Gauge size={14} aria-hidden /><span>Research prototype · not clinically validated</span></span>
          <button className="collapse" onClick={() => setCollapsed((c) => !c)} aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'} aria-pressed={collapsed}>
            {collapsed ? <ChevronRight size={16} aria-hidden /> : <ChevronLeft size={16} aria-hidden />}
          </button>
        </div>
      </aside>
      <div className="main-col">
        <header className="topbar">
          <nav aria-label="Breadcrumb" className="crumbs">
            <Link to="/app">TumorGuard</Link><span aria-hidden>/</span><strong>{title}</strong>
            {current && <><span aria-hidden>/</span><span className="case-chip mono" title="Current case">{current.id}</span></>}
          </nav>
          <div className="topbar-right">
            <span className="proto-pill">Research prototype</span>
            <StatusDot tone={st.tone} label={st.label} />
          </div>
        </header>
        <main id="main" className="content" tabIndex={-1}><ErrorBoundary key={loc.pathname}><Outlet /></ErrorBoundary></main>
      </div>
    </div>
  );
}
