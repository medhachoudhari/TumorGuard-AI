/**
 * Educational content for the landing-page brain. Standard neuroanatomy, written for a general audience.
 * It describes a TEMPLATE brain (the MNI ICBM152 2009c average of 152 adult MRI scans), not a patient, and it is
 * unrelated to TumorGuard's MRI auditing workflow: selecting a region performs no detection, segmentation or diagnosis.
 * Region boundaries on the model are APPROXIMATE (landmark planes in MNI space; the cerebellum is separated from the
 * data at the tentorial dip). See public/assets/landing/ASSETS.md.
 */
export type RegionId = 'frontal' | 'parietal' | 'temporal' | 'occipital' | 'cerebellum' | 'brainstem';

export interface Region {
  id: RegionId;
  name: string;
  /** label for the compact selector buttons */
  short: string;
  location: string;
  functions: string[];
  science: string;
  mri: string;
  /** camera direction (three.js frame: x right, y superior, -z anterior) used to bring the region into view */
  view: [number, number, number];
}

export const REGIONS: Region[] = [
  {
    id: 'frontal', name: 'Frontal lobe', short: 'Frontal',
    location: 'Front of each cerebral hemisphere, ahead of the central sulcus and above the lateral (Sylvian) fissure.',
    functions: ['Planning, decision-making and working memory', 'Voluntary movement (primary motor cortex, precentral gyrus)', 'Speech production (Broca’s area, usually in the left hemisphere)', 'Regulation of behaviour and attention'],
    science: 'The largest lobe of the human brain. Its rear border, the central sulcus, separates the motor cortex in front from the sensory cortex behind.',
    mri: 'On axial images the frontal lobes lie above the orbits. The central sulcus and precentral gyrus are common landmarks for describing where a finding sits relative to motor cortex.',
    view: [-0.55, 0.35, -0.76],
  },
  {
    id: 'parietal', name: 'Parietal lobe', short: 'Parietal',
    location: 'Upper middle of each hemisphere, between the central sulcus and the parieto-occipital sulcus.',
    functions: ['Touch, pressure, temperature and body position (primary somatosensory cortex, postcentral gyrus)', 'Spatial attention and orientation', 'Integration of sensory information', 'Reading and calculation (dominant hemisphere)'],
    science: 'The postcentral gyrus holds a body map of touch. Further back, association cortex combines vision, touch and movement into a sense of space.',
    mri: 'The postcentral gyrus lies directly behind the central sulcus. Identifying the central sulcus on axial slices is the usual way to separate frontal from parietal cortex.',
    view: [-0.45, 0.85, 0.27],
  },
  {
    id: 'temporal', name: 'Temporal lobe', short: 'Temporal',
    location: 'Side of each hemisphere, below the lateral (Sylvian) fissure, extending forward to the temporal pole.',
    functions: ['Hearing (primary auditory cortex, Heschl’s gyrus)', 'Language comprehension (Wernicke’s area, usually left)', 'Memory formation (hippocampus, medial temporal lobe)', 'Recognition of objects and faces'],
    science: 'Its medial part contains the hippocampus and amygdala, structures central to memory and emotion.',
    mri: 'Coronal images are usually preferred for the medial temporal structures such as the hippocampus, which are hard to judge on axial slices alone.',
    view: [-1, -0.12, -0.1],
  },
  {
    id: 'occipital', name: 'Occipital lobe', short: 'Occipital',
    location: 'Back of the cerebrum, behind the parieto-occipital sulcus, resting above the tentorium cerebelli.',
    functions: ['Primary visual processing (along the calcarine sulcus)', 'Analysis of shape, colour and motion', 'Passing visual information forward for recognition and spatial use'],
    science: 'The smallest of the four cerebral lobes. Each occipital lobe processes the opposite half of the visual field.',
    mri: 'The calcarine sulcus on the medial surface marks the primary visual cortex and is a reliable landmark on sagittal and axial images.',
    view: [-0.35, 0.25, 0.9],
  },
  {
    id: 'cerebellum', name: 'Cerebellum', short: 'Cerebellum',
    location: 'Posterior cranial fossa, below the occipital lobes and behind the brainstem.',
    functions: ['Coordination and timing of movement', 'Balance and posture', 'Motor learning', 'Contributions to some cognitive and language functions'],
    science: 'Although much smaller than the cerebrum, it contains more than half of the brain’s neurons, packed into tightly folded folia.',
    mri: 'It is separated from the cerebrum by the tentorium cerebelli; structures below it are described as infratentorial, those above as supratentorial.',
    view: [-0.4, -0.55, 0.73],
  },
  {
    id: 'brainstem', name: 'Brainstem', short: 'Brainstem',
    location: 'Midline stalk connecting the cerebrum with the spinal cord: midbrain, pons and medulla oblongata.',
    functions: ['Vital autonomic control (breathing, heart rate, blood pressure)', 'Origin of most cranial nerves', 'Pathways carrying motor and sensory signals', 'Arousal and sleep–wake regulation'],
    science: 'Compact and densely packed: many nerve tracts and nuclei sit within a few centimetres, so small structures carry large functional weight.',
    mri: 'A midline sagittal image shows the midbrain, pons and medulla in a single plane, with the fourth ventricle lying behind the pons and medulla.',
    view: [-0.5, -0.6, -0.62],
  },
];

export const REGION_BY_ID = Object.fromEntries(REGIONS.map((r) => [r.id, r])) as Record<RegionId, Region>;
