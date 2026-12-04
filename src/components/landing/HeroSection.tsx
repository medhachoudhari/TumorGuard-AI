import { useEffect, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { ArrowRight } from 'lucide-react';
import { InteractiveBrain } from './InteractiveBrain';

const V = '/assets/landing/';

/** Background video only where it is cheap and wanted: not with reduced motion, Save-Data, slow links or small screens. */
function useVideoAllowed(reducedMotion: boolean) {
  const [ok, setOk] = useState(false);
  useEffect(() => {
    const c = (navigator as Navigator & { connection?: { saveData?: boolean; effectiveType?: string } }).connection;
    const slow = !!c && (c.saveData || /(^|-)2g$/.test(c.effectiveType ?? ''));
    const small = window.matchMedia('(max-width: 640px)').matches;
    setOk(!reducedMotion && !slow && !small);
  }, [reducedMotion]);
  return ok;
}

export function HeroSection({ reducedMotion }: { reducedMotion: boolean }) {
  const allowVideo = useVideoAllowed(reducedMotion);
  const video = useRef<HTMLVideoElement>(null);
  // Pause the loop when the hero is off screen or the tab is hidden.
  useEffect(() => {
    const v = video.current; if (!v) return;
    v.muted = true;
    const io = new IntersectionObserver(([e]) => { if (e.isIntersecting && !document.hidden) v.play().catch(() => {}); else v.pause(); });
    io.observe(v); return () => io.disconnect();
  }, [allowVideo]);

  return (
    <section className="lp-hero" id="top" aria-labelledby="lp-hero-title">
      <div className="lp-hero-media" aria-hidden>
        {allowVideo ? (
          <video ref={video} className="lp-hero-video" muted playsInline loop autoPlay preload="auto" poster={`${V}hero-mri-poster.webp`} disablePictureInPicture tabIndex={-1}>
            <source src={`${V}hero-mri-loop.webm`} type="video/webm" />
            <source src={`${V}hero-mri-loop.mp4`} type="video/mp4" />
          </video>
        ) : (
          <img className="lp-hero-video" src={`${V}hero-mri-poster.webp`} alt="" />
        )}
        <div className="lp-hero-scrim" />
        <div className="lp-hero-grid" />
      </div>

      <div className="lp-hero-inner">
        <div className="lp-hero-copy">
          <p className="lp-kicker"><span className="lp-dot" aria-hidden />Research prototype · MRI segmentation audit</p>
          <h1 id="lp-hero-title">Don’t Just Trust the Prediction. <em>Verify&nbsp;It.</em></h1>
          <p className="lp-lead">
            An additional reliability layer for brain MRI segmentation, examining input integrity, prediction uncertainty
            and independent geometric evidence.
          </p>
          <div className="lp-cta-row">
            <Link to="/app" className="lp-btn lp-btn-primary">Explore TumorGuard <ArrowRight size={17} aria-hidden /></Link>
            <a href="#brain" className="lp-btn lp-btn-ghost">Explore the Brain</a>
          </div>
          <ul className="lp-hero-facts" aria-label="At a glance">
            <li><strong>2D U-Net</strong><span>FLAIR · T1ce · T2 in, binary whole-tumour mask out</span></li>
            <li><strong>MC Dropout</strong><span>Repeated stochastic passes expose voxel-level disagreement</span></li>
            <li><strong>Not a diagnosis</strong><span>Evidence for a specialist, never a verdict</span></li>
          </ul>
        </div>
        <div className="lp-hero-brain" id="brain">
          <InteractiveBrain reducedMotion={reducedMotion} />
        </div>
      </div>
    </section>
  );
}
