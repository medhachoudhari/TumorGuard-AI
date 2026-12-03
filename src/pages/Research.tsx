import { useState } from 'react';
import { evaluateGroundTruth } from '../api/client';
import { useBackend } from '../state/backend';
import { useCases } from '../state/cases';
import { BarChart, EmptyState, ErrorState, FileSlot, KV, Loading, Metric, MetricGrid, Note, PageHeader, Panel } from '../components/ui';
import { dash, humanize, num, pct } from '../lib/format';
import { validateFile } from '../lib/niftiHeader';

type Slot = 'prediction' | 'groundTruth' | 'mcVariance' | 'mcMean' | 'avail';

function Evaluation() {
  const [f, setF] = useState<Partial<Record<Slot, File>>>({});
  const [pr, setPr] = useState<Partial<Record<Slot, string[]>>>({});
  const [passes, setPasses] = useState('');
  const [bin, setBin] = useState(false);
  const [st, setSt] = useState<{ busy: boolean; error: unknown; ev: Record<string, any> | null }>({ busy: false, error: null, ev: null });
  const pick = (k: Slot) => (file: File | null) => {
    setF((p) => { const n = { ...p }; if (file) n[k] = file; else delete n[k]; return n; });
    setSt({ busy: false, error: null, ev: null });
    setPr((p) => ({ ...p, [k]: [] }));
    if (file) void validateFile(file).then((v) => setPr((p) => ({ ...p, [k]: v.problems })));
  };
  const needPasses = !!f.mcVariance;
  const nOk = passes === '' ? false : Number.isInteger(Number(passes)) && Number(passes) >= 2;
  const bad = Object.values(pr).some((p) => p && p.length);
  const can = !!f.prediction && !!f.groundTruth && !bad && (!needPasses || nOk) && !st.busy;
  const run = async () => {
    setSt({ busy: true, error: null, ev: null });
    try {
      const r = await evaluateGroundTruth({ prediction: f.prediction!, groundTruth: f.groundTruth!, mcVariance: f.mcVariance, mcMeanProbability: f.mcMean, sliceAvailable: f.avail, numPasses: needPasses ? Number(passes) : null, binarizeGroundTruth: bin });
      setSt({ busy: false, error: null, ev: r.evaluation });
    } catch (e) { setSt({ busy: false, error: e, ev: null }); }
  };
  const ev = st.ev;
  return (
    <Panel title="Ground-truth evaluation (single case)" aside={<code className="small">POST /evaluate/ground-truth</code>}>
      <Note tone="warn">Research use only. The reference you upload is used only to describe this one case; it is never fed to the model. A per-case Dice is not a benchmark of the model and must not be quoted as one.</Note>
      <div className="slots">
        <FileSlot id="ev-pred" label="Predicted mask" required hint="e.g. tumor_mask.nii from the analysis zip" file={f.prediction ?? null} onFile={pick('prediction')} error={pr.prediction} />
        <FileSlot id="ev-gt" label="Ground-truth mask" required hint="same grid as the prediction" file={f.groundTruth ?? null} onFile={pick('groundTruth')} error={pr.groundTruth} />
        <FileSlot id="ev-var" label="MC variance (optional)" hint="mc_variance.nii" file={f.mcVariance ?? null} onFile={pick('mcVariance')} error={pr.mcVariance} />
        <FileSlot id="ev-mean" label="MC mean probability (optional)" file={f.mcMean ?? null} onFile={pick('mcMean')} error={pr.mcMean} />
        <FileSlot id="ev-av" label="Slice availability (optional)" hint="slice_available.nii" file={f.avail ?? null} onFile={pick('avail')} error={pr.avail} />
      </div>
      <div className="inline-form">
        <label>MC passes T (needed with MC variance)<input type="number" min={2} value={passes} onChange={(e) => setPasses(e.target.value)} disabled={!needPasses} aria-invalid={needPasses && !nOk} /></label>
        <label className="check"><input type="checkbox" checked={bin} onChange={(e) => setBin(e.target.checked)} /> Treat ground-truth labels &gt; 0 as tumour (BraTS multi-label)</label>
        <button className="btn btn-primary" disabled={!can} onClick={run}>Evaluate</button>
      </div>
      {st.busy && <Loading label="Evaluating" />}
      {st.error ? <ErrorState error={st.error} title="Evaluation failed" /> : null}
      {ev && (
        <div className="external-result">
          <h3 className="sub">Overlap</h3>
          <MetricGrid><Metric label="Dice" value={num(ev.overlap.dice, 4)} /><Metric label="IoU" value={num(ev.overlap.iou, 4)} /><Metric label="Precision" value={num(ev.overlap.precision, 4)} /><Metric label="Recall" value={num(ev.overlap.recall, 4)} /></MetricGrid>
          <p className="muted small">{ev.overlap.note}</p>
          <h3 className="sub">Volume and surface</h3>
          <MetricGrid><Metric label="Predicted" value={num(ev.volume.prediction_mm3, 1)} unit="mm³" /><Metric label="Reference" value={num(ev.volume.ground_truth_mm3, 1)} unit="mm³" /><Metric label="Relative difference" value={pct(ev.volume.relative_difference)} />
            {ev.surface ? <><Metric label="HD95" value={num(ev.surface.hd95_mm, 2)} unit="mm" /><Metric label="Hausdorff" value={num(ev.surface.hausdorff_mm, 2)} unit="mm" /><Metric label="ASSD" value={num(ev.surface.assd_mm, 2)} unit="mm" /></> : <Metric label="Surface distances" value="unavailable" hint="a mask is empty" />}</MetricGrid>
          {ev.uncertainty_vs_error && <><h3 className="sub">Uncertainty versus error (this case)</h3>
            <MetricGrid><Metric label="Error voxels in ROI" value={num(ev.uncertainty_vs_error.error_voxels, 0)} /><Metric label="Mean variance at error voxels" value={num(ev.uncertainty_vs_error.mean_variance_at_error_voxels)} /><Metric label="Mean variance at correct voxels" value={num(ev.uncertainty_vs_error.mean_variance_at_correct_voxels)} /><Metric label="AUROC variance → error" value={num(ev.uncertainty_vs_error.auroc_variance_detects_error, 3)} /></MetricGrid>
            <p className="muted small">{ev.uncertainty_vs_error.note}</p></>}
          {ev.probability_agreement && <><h3 className="sub">Probability agreement (descriptive, not calibration)</h3>
            <BarChart title="Brier score" bars={[{ label: 'All processed voxels', value: ev.probability_agreement.all_processed_voxels?.brier }, { label: 'ROI around masks', value: ev.probability_agreement.roi_around_masks?.brier }]} />
            <p className="muted small">{ev.probability_agreement.note}</p></>}
          <KV rows={Object.entries(ev.input ?? {}).filter(([, v]) => typeof v !== 'object').map(([k, v]): [string, string] => [humanize(k), String(v)])} />
          <ul className="plain">{(ev.limitations as string[]).map((l, i) => <li key={i}>{l}</li>)}</ul>
        </div>
      )}
    </Panel>
  );
}

export default function Research() {
  const { cases } = useCases();
  const { model } = useBackend();
  const done = cases.filter((c) => c.status === 'complete' && c.report);
  return (
    <>
      <PageHeader title="Research & evaluation" subtitle="Model documentation, run comparison and optional single-case evaluation. Kept separate from per-case audit evidence." />
      <Note tone="warn"><strong>No performance benchmark is shown here.</strong> This repository contains no validation results, the patient split used for training is unknown, and synthetic tests check plumbing only. Any metric on this page is computed from files you upload or from runs you made in this browser.</Note>
      <Panel title="Model documentation">
        {!model ? <p className="muted">Model information unavailable while the backend is disconnected.</p> : (
          <>
            <KV rows={[['Architecture', model.architecture], ['Task', model.task], ['Output', model.output], ['Input size', `${model.input_size}×${model.input_size} (per axial slice)`], ['Parameters', num(model.parameter_count, 0)], ['Checkpoint epoch', String(model.checkpoint_metadata?.epoch ?? dash)], ['Checkpoint SHA-256', model.checkpoint_sha256 ?? dash]]} />
            <h3 className="sub">Limitations stated by the backend</h3><ul className="plain">{model.limitations.map((l, i) => <li key={i}>{l}</li>)}</ul>
          </>
        )}
      </Panel>
      <Panel title="Run comparison (cases analysed in this browser)">
        {!done.length ? <EmptyState title="No completed analyses">Comparisons use only real runs recorded in this browser.</EmptyState> : (
          <>
            <table className="table"><thead><tr><th>Case</th><th>MC passes</th><th>Seed</th><th>Batch</th><th>Volume (cm³)</th><th>Indecisive (mask)</th><th>Det. vs MC Dice</th><th>Stability min Dice</th></tr></thead>
              <tbody>{done.map((c) => { const r = c.report!; const u = r.uncertainty_audit; return (
                <tr key={c.id}><td className="mono">{c.id}</td><td>{r.metadata.inference.num_passes || 'off'}</td><td>{r.metadata.inference.seed ?? 'unseeded'}</td><td>{r.metadata.inference.batch_size}</td>
                  <td>{num(r.geometry_audit?.summary.total_volume_cm3, 2)}</td><td>{pct(u?.decisiveness?.indecisive_fraction_of_mask)}</td><td>{num(u?.deterministic_vs_mc_mask?.dice_deterministic_vs_mc_mean_mask, 4)}</td><td>{num(r.stability?.min_pairwise_dice, 4)}</td></tr>); })}</tbody></table>
            <p className="muted small">Differences between rows reflect different inputs and settings. Seeded results depend on batch size and device. These are descriptive values, not accuracy.</p>
          </>
        )}
      </Panel>
      <Evaluation />
      <Panel title="Not available in this build">
        <ul className="plain"><li>Patient-level or cohort evaluation, and validation metrics on a held-out set.</li><li>Calibration of MC Dropout uncertainty (needs a separate validation dataset).</li><li>Verification of the assumed LPS model orientation on real BraTS data.</li><li>WT / TC / ET sub-region outputs and any grading or staging.</li></ul>
      </Panel>
    </>
  );
}
