# TumorGuard frontend (command centre)

React 19 + TypeScript (strict) + Vite. A research-prototype interface for the Python backend described in
[`BACKEND.md`](BACKEND.md). It performs **no in-browser inference** and fabricates nothing: every number, mask and map comes
from a backend response or from files you upload. It is **not clinically validated**.

## Run
```bash
# 1. backend (needs models/tumorguard_model.pt; see BACKEND.md)
uvicorn server:app --host 127.0.0.1 --port 8000
# 2. frontend
npm install
npm run dev            # http://localhost:3000   (proxies /api/* to the backend)
npm run build          # production build into dist/
npm run preview        # serves dist/ on :3000 with the same /api proxy
npx tsc --noEmit       # strict type check
```
Configuration (see `.env.example`): `VITE_API_BASE_URL` (default `/api`) and `VITE_BACKEND_PROXY_TARGET`
(default `http://127.0.0.1:8000`). The backend has **no CORS middleware**, so the browser reaches it through the Vite
dev/preview proxy. A static deployment must either serve the app and API from one origin (reverse proxy) or enable CORS on
the server; the frontend does not change the backend.

## Structure
```
src/
  main.tsx, App.tsx          providers + routes (viewer and uncertainty pages are lazy-loaded; Niivue is large)
  api/        types.ts       TypeScript mirrors of the Pydantic schemas and audit blocks (taken from real responses)
              client.ts      the only place that talks to the backend: typed endpoints, ApiError, upload progress
  state/      backend.tsx    /health + /model/info + /openapi.json polling (connected / degraded / disconnected)
              cases.tsx      cases, analysis jobs; metadata + reports in localStorage, voxel data in memory only
  components/ Shell.tsx      sidebar, top bar, breadcrumb, status      ui.tsx   panels, metrics, warnings, states,
              NiivuePane.tsx Niivue canvas wrapper                              file slots, charts (real data only)
  pages/      Overview, Cases, NewAnalysis, Viewer, GeometryLab, SignalLab, UncertaintyLab, Reports, Research, Settings
  lib/        niftiHeader.ts  advisory header pre-check (dims, spacing, sform)   volumeData.ts  NaN-safe float maps
              slices.ts       peak-mask slice from the geometry audit            format.ts      number formatting
  legacy/     the previous browser-only simulation, retained, not routed, excluded from tsconfig (see its README)
```

## Pages and the backend routes they use
| Page | Route | Backend |
|---|---|---|
| Overview | `/` | `GET /health`, `GET /model/info`, `GET /openapi.json` (to show which evidence routes are exposed) |
| MRI Cases | `/cases` | none (local case records) |
| New Analysis | `/analysis/new` | `POST /predict/volume?format=zip` (one inference returns NIfTI outputs + `report.json` with all audits) |
| MRI Viewer | `/viewer` | uses the uploaded files and the returned `tumor_mask.nii` |
| Geometry Lab | `/geometry` | case `geometry_audit`; `POST /geometry/analyze` for an uploaded mask |
| Signal Lab | `/signal` | case `signal_audit`; `POST /signal/analyze` for an uploaded mask + modalities |
| Uncertainty Lab | `/uncertainty` | case `uncertainty_audit`, `stability`, returned `mc_*.nii` maps |
| Audit Reports | `/reports` | case `audit_report`; `POST /audit/report` to rebuild from stored blocks |
| Research & Evaluation | `/research` | `GET /model/info`, `POST /evaluate/ground-truth` (single-case, user-supplied reference) |
| Settings | `/settings` | connection info; clears local data |

## Behaviour that matters
- **Never simulates.** Analysis starts only when `/health` reports a loaded model; failures show the backend’s own error codes and messages.
- **Three inputs only** (FLAIR, T1ce, T2). `seg` is never sent. A browser-side header pre-check (dims, spacing, sform) is advisory; the backend is authoritative.
- **Persistence.** Case metadata and returned reports persist in `localStorage`. MRI volumes, masks and maps are **never persisted**; after a reload the report remains but the viewer asks you to re-run. Case IDs must be anonymised; file names are stored with the case.
- **Viewer.** Niivue, axial view: modality switch, slice slider/keys, overlay toggle and opacity, source-vs-prediction layout, zoom/pan, radiological convention, orientation labels. Opens on the slice with most predicted voxels, derived from the geometry audit. Slices the model skipped are flagged.
- **Uncertainty maps.** NaN (unprocessed slices) is drawn transparent, never as zero. Colour scales are per case.
- **Wording.** No combined score, grade, diagnosis or correct/incorrect label. Observed evidence, potential concerns and unavailable evidence are always shown separately; thresholds are labelled provisional and not clinically validated.

- **Geometry Lab 3D view (display only).** On request ("Show 3D view") a Web Worker decompresses the mask, crops it to its bounding box plus a margin and block-max-pools it to ≤ 96 voxels on the longest axis, producing a **separate** uint8 NIfTI that Niivue draws in render mode (`src/lib/vizVolume.ts`, `vizWorker.ts`, `vizClient.ts`, `components/Mask3DView.tsx`). The source file is never modified or resampled; the display copy keeps the original orientation and voxel proportions; no reported measurement is derived from it (all come from the backend on the full-resolution mask). Progress and Cancel are shown; finished previews are cached per mask (same file object), and returning to the page does not rebuild them. An empty mask shows a message instead of a 3D view. If WebGL2 or Web Workers are unavailable the 3D panel says so and the measurements remain available.
- **Failure containment.** Each page renders inside an error boundary, so a render exception shows a message and leaves navigation usable instead of a blank screen. An empty predicted mask (`status: "empty"`, `spatial: null`) is handled explicitly in the Geometry Lab.

## Testing
`node tests/frontend/vizVolume.test.mjs` runs 18 dependency-free unit tests of the display-copy builder (brute-force pooling reference, world-position placement of every foreground voxel for sform/qform/flipped/anisotropic grids, source bytes unchanged, datatypes, gzip, malformed input, a 240×240×155 grid); it bundles the TypeScript with esbuild (already a Vite dependency). No JavaScript test runner is configured (none was added). Verification performed: `tsc --noEmit` (strict), `vite build`, and a scripted Chromium
end-to-end run (Playwright) against the live backend covering empty states, upload validation, a real analysis, viewer rendering and overlay,
all labs, report sections and download, the `/audit/report` and `/evaluate/ground-truth` calls, backend rejection, reload persistence and backend disconnection.
These runs used synthetic phantoms and say nothing about real-MRI performance.

## Needs backend support / not implemented
- Server-side case storage or history (cases live in this browser only).
- Real progress for inference (the server reports none; the UI shows upload progress then an indeterminate state).
- Authentication (none exists, so no login or profile UI).
- CORS on the server (use the proxy or a reverse proxy).
- A multi-slice-view or 3D render, per-component overlays, and sub-region (WT/TC/ET) views: the model outputs one binary whole-tumour mask.
- Validation metrics, calibration and OOD/familiarity: unavailable by design, and labelled so in the UI.
