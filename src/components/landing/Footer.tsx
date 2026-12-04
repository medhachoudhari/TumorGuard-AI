import { Link } from 'react-router-dom';
import { ArrowRight } from 'lucide-react';
import { Logo } from './Logo';

export function FinalCta() {
  return (
    <section className="lp-section lp-final" aria-labelledby="lp-final-title">
      <div className="lp-final-bg" aria-hidden />
      <div className="lp-wrap lp-final-inner" data-reveal>
        <h2 id="lp-final-title">A prediction is only <em>the beginning.</em></h2>
        <p>Explore how TumorGuard examines the integrity and reliability of AI-generated brain MRI segmentation.</p>
        <Link to="/app" className="lp-btn lp-btn-primary lp-btn-large">Explore the Platform <ArrowRight size={18} aria-hidden /></Link>
      </div>
    </section>
  );
}

export function Footer() {
  return (
    <footer className="lp-footer" id="about">
      <div className="lp-wrap">
        <div className="lp-footer-grid">
          <div className="lp-footer-brand">
            <div className="lp-brand"><Logo /><span className="lp-brand-text"><strong>TumorGuard</strong><small>AI Prediction Reliability System</small></span></div>
            <p>
              An additional reliability layer for AI brain MRI segmentation. It validates the input, measures prediction
              uncertainty and geometry, and reports the evidence for specialist review.
            </p>
          </div>
          <nav aria-label="Footer">
            <h2>Explore</h2>
            <ul>
              <li><a href="#overview">Overview</a></li>
              <li><a href="#technology">Technology</a></li>
              <li><a href="#how-it-works">How It Works</a></li>
              <li><a href="#research">Research</a></li>
              <li><Link to="/app">Open the platform</Link></li>
            </ul>
          </nav>
          <div className="lp-footer-about">
            <h2>About</h2>
            <p><strong>Team Hello World</strong><br />Medha Choudhari and Adithya D<br />Computer Science and Engineering<br />Bapuji Institute of Engineering and Technology, Davangere</p>
          </div>
        </div>
        <p className="lp-disclaimer">
          <strong>Research prototype.</strong> TumorGuard is not a medical device, is not clinically validated and must not be used
          for diagnosis or treatment decisions. Outputs are technical evidence for review by qualified specialists. The 3D brain on
          this page is an educational model of an average template brain and is unrelated to any patient or analysis.
        </p>
        <div className="lp-footer-base">
          <span>© 2026 TumorGuard</span>
          <span className="lp-credit">
            Brain model and background imagery derived from the MNI ICBM152 2009c template, © 1993–2004 Louis Collins, McConnell
            Brain Imaging Centre, Montreal Neurological Institute, McGill University (Fonov et al., 2009, 2011).
          </span>
        </div>
      </div>
    </footer>
  );
}
