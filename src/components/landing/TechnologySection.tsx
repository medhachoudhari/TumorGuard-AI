const GROUPS: { name: string; items: [string, string][] }[] = [
  { name: 'Model & inference', items: [
    ['PyTorch', 'Runs the 2D U-Net and its Monte Carlo Dropout passes'],
    ['U-Net', 'Encoder–decoder segmentation network, 3 input channels, 1 output'],
    ['Monte Carlo Dropout', 'Dropout kept active at inference to measure output variability'],
  ] },
  { name: 'Medical imaging & science', items: [
    ['NIfTI', 'Standard neuroimaging volume format, with voxel-to-world affine'],
    ['NiBabel', 'Reads and writes NIfTI headers and volumes'],
    ['NumPy · SciPy', 'Array maths, connected components and distance transforms'],
    ['scikit-image', 'Marching-cubes surfaces for 3D shape measurement'],
  ] },
  { name: 'Service', items: [
    ['Python', 'The analysis package and command-line tools'],
    ['FastAPI', 'HTTP API between the analysis engine and the workspace'],
    ['Pydantic', 'Schema validation of responses and the audit report'],
  ] },
  { name: 'Workspace', items: [
    ['React', 'The TumorGuard workspace interface'],
    ['TypeScript', 'Typed front-end code throughout'],
    ['Vite', 'Development server and production build'],
    ['Niivue', 'WebGL viewer for MRI volumes and overlays in the browser'],
  ] },
];

export function TechnologySection() {
  return (
    <section className="lp-section lp-tech" id="technology" aria-labelledby="lp-tech-title">
      <div className="lp-wrap">
        <div className="lp-split">
          <div className="lp-section-head" data-reveal>
            <p className="lp-eyebrow">Technology</p>
            <h2 id="lp-tech-title">Built on a modern, <em>research-oriented</em> stack</h2>
            <p className="lp-sub">Every component listed here is used in the current codebase. Open tools, open formats, and nothing that hides how a number was produced.</p>
          </div>
          <div className="lp-stack" data-reveal>
            {GROUPS.map((g) => (
              <div key={g.name} className="lp-stack-group">
                <h3>{g.name}</h3>
                <ul>{g.items.map(([n, d]) => <li key={n}><strong>{n}</strong><span>{d}</span></li>)}</ul>
              </div>
            ))}
          </div>
        </div>
      </div>
    </section>
  );
}
