# Landing-page assets

All files in this folder were **generated for this project** from one openly licensed source, the MNI ICBM152 2009c
brain template. No stock footage, purchased model, third-party 3D asset or external CDN is used. Every asset is served
locally from `public/assets/landing/`.

## Source data

| | |
|---|---|
| Dataset | MNI ICBM152 2009c Nonlinear Asymmetric template, T1-weighted, brain-extracted, 1 mm (`mni_icbm152_t1_tal_nlin_asym_09c_brain.nii.gz`, 193 × 229 × 193 voxels, SHA-256 `5fc7a81b…5c64506`) |
| Original source | http://www.bic.mni.mcgill.ca/ServicesAtlases/ICBM152NLin2009 (archive: http://www.bic.mni.mcgill.ca/~vfonov/icbm/2009/mni_icbm152_nlin_asym_09c_nifti.zip) |
| How it was obtained | Bundled copy in the `atlasreader` 0.3.2 Python package (PyPI, BSD-3-Clause), file `atlasreader/data/templates/…`. That package's data README documents the download from the URL above and the brain-masking step. The MNI site itself could not be reached from the build environment, so the licence below is quoted from the package's README and was not re-checked on the MNI site. |
| Creator | Vladimir Fonov, Alan Evans, Robert McKinstry, Louis Collins and colleagues, McConnell Brain Imaging Centre, Montreal Neurological Institute, McGill University |
| References | Fonov V, Evans AC, Botteron K, Almli CR, McKinstry RC, Collins DL. *Unbiased average age-appropriate atlases for pediatric studies.* NeuroImage 54(1), 2011. Fonov VS, Evans AC, McKinstry RC, Almli CR, Collins DL. *Unbiased nonlinear average age-appropriate brain templates from birth to adulthood.* NeuroImage 47 (Suppl 1), S102, 2009. |

### Licence (reproduced in full, as it requires)

> Copyright (C) 1993-2004 Louis Collins, McConnell Brain Imaging Centre, Montreal Neurological Institute, McGill
> University. Permission to use, copy, modify, and distribute this software and its documentation for any purpose and
> without fee is hereby granted, provided that the above copyright notice appear in all copies. The authors and McGill
> University make no representations about the suitability of this software for any purpose. It is provided "as is"
> without express or implied warranty. The authors are not responsible for any data loss, equipment damage, property
> loss, or injury to subjects or patients resulting from the use or misuse of this software package.

**Attribution:** the copyright notice is reproduced here and, in short form with the references, in the landing-page
footer. Keep both if these files are copied elsewhere.

The template is an average of 152 adult scans. It is not a patient scan and contains no identifiable data.

## Files

| File | Size | What it is | Made by / optimisation |
|---|---|---|---|
| `brain-icbm152.glb` | 494,788 B (483 KiB) | 3D surface of the template brain, 110,000 triangles, six named nodes: `frontal`, `parietal`, `temporal`, `occipital`, `cerebellum`, `brainstem`. Attributes: position and a grey cavity (ambient-occlusion) colour; normals are computed in the browser. No textures. Requires `EXT_meshopt_compression` and `KHR_mesh_quantization` (decoder bundled with three.js, no network fetch). | Gaussian smoothing (σ 0.8 voxel), threshold at the CSF/grey-matter boundary, largest connected component, marching cubes, Taubin smoothing, quadric decimation to 110k faces (`fast-simplification`), winding corrected outward, exported with `trimesh` (2,242,020 B). Then compressed with `gltfpack` 0.25.0 (MIT): `-cc -kn -km -vp 14 -vc 8`, i.e. meshopt compression, 14-bit positions (about 0.1 mm), 8-bit colours, 78 % smaller, triangle count unchanged. Units: MNI millimetres ÷ 100, centred; axes x right, y superior, −z anterior. |
| `brain-poster.webp` | about 30 KB | 900 × 900 still of the same model (transparent background). Shown while the 3D model loads and as the fallback when WebGL is unavailable. | Rendered by the landing page's own three.js scene in headless Chromium (SwiftShader), cropped, WebP q82. |
| `hero-mri-loop.mp4` | 720,916 B | 14 s seamless loop, 1280 × 720, 24 fps, H.264 High, no audio track, `+faststart`. Abstract, slowly drifting, edge-lit close-ups of axial template slices in the site's teal palette. | Frames rendered in Python (NumPy/SciPy) from the template, encoded with ffmpeg (`libx264 -preset slow -crf 27`). |
| `hero-mri-loop.webm` | 242,916 B | Same loop, VP9, no audio. Offered first; MP4 is the fallback. | ffmpeg `libvpx-vp9 -crf 40 -b:v 0`. |
| `hero-mri-poster.webp` | 10,156 B | First frame of the loop. Video poster, hero background before the video starts, and the static background when video is not played (reduced motion, Save-Data/2G, screens ≤ 640 px). Also used, dimmed, behind the final call to action. | Extracted frame, WebP. |

### What the brain regions are, and are not

The six regions are an **approximate, educational** division of the template surface, not an atlas segmentation:

* **Brainstem:** an elliptical column below the diencephalon plus the medulla.
* **Cerebellum:** separated from the cerebrum using the template's own intensity minimum at the tentorium.
* **Lobes:** split with simple landmark planes in MNI space:
  * an oblique central sulcus;
  * a Sylvian line for the temporal lobe;
  * a parieto-occipital plane.

Lobe boundaries can therefore be off by roughly a gyrus, and the edges are jagged at mesh resolution. Atlases with
exact lobe labels were checked. AAL2 (its README gives the licence as "Unknown") and the non-commercial atlases were
rejected because their licences were unclear or restrictive. The page says that the boundaries are approximate.

The model is not connected to TumorGuard's analysis. It shows no tumour, makes no detection and uses no patient data.

## New npm dependencies (landing page only)

| Package | Version | Licence | Why |
|---|---|---|---|
| `three` | 0.187.0 | MIT | WebGL rendering, GLTF loading and orbit controls for the 3D brain. It is loaded with a dynamic `import()` only after the landing page's first paint, so it is in its own chunk and never in the workspace (`/app`) bundle. No peer dependencies. |
| `@types/three` (dev) | 0.187.0 | MIT | TypeScript types for `three`. |
| `@fontsource-variable/inter` | 5.3.0 | OFL-1.1 | Body typeface, self-hosted (no request to Google Fonts). |
| `@fontsource/instrument-serif` | 5.3.0 | OFL-1.1 | Display typeface for headings. |
| `@fontsource-variable/jetbrains-mono` | 5.3.0 | OFL-1.1 | Labels and formulas. |

The fonts are imported only by `src/pages/LandingPage.tsx`, so the workspace keeps its existing system font stack.
Nothing was upgraded or removed, and no `--force` or `--legacy-peer-deps` was used.
