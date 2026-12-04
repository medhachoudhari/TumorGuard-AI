import { useEffect, useState } from 'react';
import '@fontsource-variable/inter';
import '@fontsource/instrument-serif/400.css';
import '@fontsource/instrument-serif/400-italic.css';
import '@fontsource-variable/jetbrains-mono';
import '../styles/landing.css';
import { Navigation } from '../components/landing/Navigation';
import { HeroSection } from '../components/landing/HeroSection';
import { ProblemSection } from '../components/landing/ProblemSection';
import { ArchitectureSection } from '../components/landing/ArchitectureSection';
import { WorkflowSection } from '../components/landing/WorkflowSection';
import { TechnologySection } from '../components/landing/TechnologySection';
import { ReliabilitySection } from '../components/landing/ReliabilitySection';
import { ResearchSection } from '../components/landing/ResearchSection';
import { FinalCta, Footer } from '../components/landing/Footer';

function useReducedMotion() {
  const q = '(prefers-reduced-motion: reduce)';
  const [r, setR] = useState(() => window.matchMedia(q).matches);
  useEffect(() => {
    const m = window.matchMedia(q); const on = () => setR(m.matches);
    m.addEventListener('change', on); return () => m.removeEventListener('change', on);
  }, []);
  return r;
}

/** Public landing page ('/'). Self-contained: styles are scoped under .lp, and the app shell lives at /app. */
export default function LandingPage() {
  const reducedMotion = useReducedMotion();

  // Page-level background/scrolling for the landing page only; removed again when leaving for the app.
  useEffect(() => {
    const el = document.documentElement;
    el.classList.add('lp-html');
    return () => el.classList.remove('lp-html');
  }, []);

  // Reveal sections as they enter the viewport (content is visible by default without JS or with reduced motion).
  useEffect(() => {
    const root = document.querySelector('.lp');
    if (!root || reducedMotion || !('IntersectionObserver' in window)) return;
    root.classList.add('lp-anim');
    const io = new IntersectionObserver((entries) => entries.forEach((e) => {
      if (e.isIntersecting) { e.target.classList.add('is-in'); io.unobserve(e.target); }
    }), { rootMargin: '0px 0px -8% 0px', threshold: 0.08 });
    root.querySelectorAll('[data-reveal]').forEach((n) => io.observe(n));
    return () => { io.disconnect(); root.classList.remove('lp-anim'); };
  }, [reducedMotion]);

  return (
    <div className="lp">
      <a className="lp-skip" href="#lp-main">Skip to content</a>
      <Navigation />
      <main id="lp-main" tabIndex={-1}>
        <HeroSection reducedMotion={reducedMotion} />
        <ProblemSection />
        <ArchitectureSection />
        <WorkflowSection />
        <TechnologySection />
        <ReliabilitySection />
        <ResearchSection />
        <FinalCta />
      </main>
      <Footer />
    </div>
  );
}
