import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { ArrowUpRight, Menu, X } from 'lucide-react';
import { Logo } from './Logo';

const LINKS = [
  { href: '#overview', label: 'Overview' },
  { href: '#technology', label: 'Technology' },
  { href: '#how-it-works', label: 'How It Works' },
  { href: '#research', label: 'Research' },
  { href: '#about', label: 'About' },
];

export function Navigation() {
  const [scrolled, setScrolled] = useState(false);
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState('');
  // scroll-spy: the last section whose top has passed 40% of the viewport height; none while in the hero
  useEffect(() => {
    const ids = LINKS.map((l) => l.href.slice(1));
    let raf = 0;
    const update = () => {
      raf = 0;
      const line = window.innerHeight * 0.4;
      let cur = '';
      for (const id of ids) { const el = document.getElementById(id); if (el && el.getBoundingClientRect().top <= line) cur = id; }
      const de = document.documentElement;
      if (window.scrollY + window.innerHeight >= de.scrollHeight - 4) cur = ids[ids.length - 1]; // footer reached
      setActive(cur);
      setScrolled(window.scrollY > 24);
    };
    const on = () => { if (!raf) raf = requestAnimationFrame(update); };
    update(); window.addEventListener('scroll', on, { passive: true }); window.addEventListener('resize', on);
    return () => { cancelAnimationFrame(raf); window.removeEventListener('scroll', on); window.removeEventListener('resize', on); };
  }, []);
  useEffect(() => {
    if (!open) return;
    const esc = (e: KeyboardEvent) => e.key === 'Escape' && setOpen(false);
    window.addEventListener('keydown', esc); return () => window.removeEventListener('keydown', esc);
  }, [open]);
  return (
    <header className={`lp-nav ${scrolled ? 'is-scrolled' : ''} ${open ? 'is-open' : ''}`}>
      <div className="lp-nav-inner">
        <a href="#top" className="lp-brand" aria-label="TumorGuard, back to top">
          <Logo />
          <span className="lp-brand-text"><strong>TumorGuard</strong><small>AI Prediction Reliability System</small></span>
        </a>
        <nav aria-label="Landing page sections" id="lp-menu">
          <ul>
            {LINKS.map((l) => <li key={l.href}><a href={l.href} aria-current={active === l.href.slice(1) ? 'location' : undefined} onClick={() => setOpen(false)}>{l.label}</a></li>)}
          </ul>
          <Link to="/app" className="lp-btn lp-btn-small lp-btn-primary lp-nav-cta">Explore Platform <ArrowUpRight size={15} aria-hidden /></Link>
        </nav>
        <button type="button" className="lp-menu-btn" aria-expanded={open} aria-controls="lp-menu" aria-label={open ? 'Close menu' : 'Open menu'} onClick={() => setOpen((o) => !o)}>
          {open ? <X size={20} aria-hidden /> : <Menu size={20} aria-hidden />}
        </button>
      </div>
    </header>
  );
}
