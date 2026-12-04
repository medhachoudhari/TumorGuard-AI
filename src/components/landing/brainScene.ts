/**
 * Framework-free three.js scene for the landing-page brain (loaded lazily, never part of the app bundle).
 * The model is a surface of the MNI ICBM152 2009c template with one named mesh per region (see ASSETS.md).
 */
import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { MeshoptDecoder } from 'three/examples/jsm/libs/meshopt_decoder.module.js';
import type { RegionId } from './regions';

export interface BrainSceneOptions {
  url: string;
  reducedMotion: boolean;
  onProgress?: (fraction: number | null) => void;
  onHover?: (id: RegionId | null) => void;
  onSelect?: (id: RegionId) => void;
  /** called once if the device renders too slowly for continuous rotation; rotation is then stopped */
  onSlow?: () => void;
  /** pixels of the canvas's right side covered by an overlay; the brain is framed in the remaining space */
  getOverlap?: () => number;
}
export interface BrainScene {
  select(id: RegionId | null, view?: [number, number, number]): void;
  reset(): void;
  rotate(dAzimuth: number, dPolar: number): void;
  zoom(factor: number): void;
  setAutoRotate(on: boolean): void;
  dispose(): void;
}

const IDS: RegionId[] = ['frontal', 'parietal', 'temporal', 'occipital', 'cerebellum', 'brainstem'];
const BASE = new THREE.Color('#cbc2c4');      // tissue, faintly warm
const ACCENT = new THREE.Color('#4fe3d4');    // TumorGuard teal
const HOME = new THREE.Vector3(-0.78, 0.3, -0.55).normalize();
const FOV = 28;
const T = Math.tan((FOV / 2) * Math.PI / 180);
/** distance at which the model's widest (lateral) outline, about 1.8 x 1.45 units, fits ~92% of the free width and ~64% of the height */
function fitDistance(w: number, h: number, overlap: number) {
  const free = Math.max(120, w - overlap);
  return Math.max(1.45 / (2 * T * 0.64), (1.8 * h) / (2 * T * 0.92 * free));
}

export function webglAvailable(): boolean {
  try {
    const c = document.createElement('canvas');
    return !!(c.getContext('webgl2') || c.getContext('webgl'));
  } catch { return false; }
}

export async function createBrainScene(canvas: HTMLCanvasElement, o: BrainSceneOptions): Promise<BrainScene> {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: 'high-performance', });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 0.95;

  const scene = new THREE.Scene();
  const pmrem = new THREE.PMREMGenerator(renderer);
  const env = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
  scene.environment = env;
  scene.environmentIntensity = 0.35;

  const camera = new THREE.PerspectiveCamera(FOV, 1, 0.1, 80);
  let home = 4.6;
  camera.position.copy(HOME).multiplyScalar(home);

  // lighting: cool sky / violet ground, warm key, teal rim from behind
  scene.add(new THREE.HemisphereLight(0xb4d2ff, 0x140f26, 0.55));
  const key = new THREE.DirectionalLight(0xfff1e6, 1.9); key.position.set(-3, 4, -2.5); scene.add(key);
  const rim = new THREE.DirectionalLight(0x48d9ff, 3.2); rim.position.set(2.5, 1.5, 4); scene.add(rim);
  const fill = new THREE.DirectionalLight(0x8a7dff, 0.55); fill.position.set(3, -2, -3); scene.add(fill);

  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true; controls.dampingFactor = 0.08;
  controls.enablePan = false;
  controls.rotateSpeed = 0.7; controls.zoomSpeed = 0.8;
  controls.autoRotate = !o.reducedMotion; controls.autoRotateSpeed = 0.55;

  const gltf = await new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).loadAsync(o.url, (e) => o.onProgress?.(e.total ? e.loaded / e.total : null));
  const root = gltf.scene;
  const meshes = new Map<RegionId, THREE.Mesh>();
  const mats = new Map<RegionId, THREE.MeshPhysicalMaterial>();
  root.traverse((obj) => {
    const m = obj as THREE.Mesh;
    if (!m.isMesh) return;
    const id = (IDS.find((k) => m.name.startsWith(k)) ?? IDS.find((k) => m.parent?.name.startsWith(k))) as RegionId | undefined;
    if (!id) return;
    (m.material as THREE.Material).dispose();
    if (!m.geometry.getAttribute('normal')) m.geometry.computeVertexNormals(); // the asset stores positions + cavity colours only
    // deepen the baked cavity shading so sulci read clearly under soft light
    const col = m.geometry.getAttribute('color') as THREE.BufferAttribute | undefined;
    if (col) for (let i = 0; i < col.count; i++) { const v = Math.pow(col.getX(i), 1.7); col.setXYZ(i, v, v, v); }
    const mat = new THREE.MeshPhysicalMaterial({
      color: BASE, vertexColors: true, roughness: 0.52, metalness: 0,
      clearcoat: 0.35, clearcoatRoughness: 0.45, sheen: 0.6, sheenRoughness: 0.5, sheenColor: new THREE.Color('#7fd8ff'),
      emissive: ACCENT, emissiveIntensity: 0,
    });
    m.material = mat; m.userData.region = id;
    meshes.set(id, m); mats.set(id, mat);
  });
  scene.add(root);
  o.onProgress?.(1);

  let hovered: RegionId | null = null, selected: RegionId | null = null;
  const target = new Map<RegionId, number>(IDS.map((k) => [k, 0]));
  let dirty = true; // render only when something changed: idle frames cost nothing
  const paint = () => { IDS.forEach((k) => target.set(k, k === selected ? 0.42 : k === hovered ? 0.18 : 0)); dirty = true; };

  // camera fly-to (spherical lerp of the direction; distance eased to a closer view)
  let fly: null | { from: THREE.Vector3; to: THREE.Vector3; d0: number; d1: number; t0: number; ms: number } = null;
  const flyTo = (dir: THREE.Vector3, dist: number) => {
    const from = camera.position.clone().normalize();
    if (o.reducedMotion) { camera.position.copy(dir).multiplyScalar(dist); dirty = true; return; }
    fly = { from, to: dir.clone().normalize(), d0: camera.position.length(), d1: dist, t0: performance.now(), ms: 900 };
  };

  // picking
  const ray = new THREE.Raycaster(); const ndc = new THREE.Vector2();
  const pick = (ev: PointerEvent): RegionId | null => {
    const r = canvas.getBoundingClientRect();
    ndc.set(((ev.clientX - r.left) / r.width) * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(ndc, camera);
    const hit = ray.intersectObjects([...meshes.values()], false)[0];
    return (hit?.object.userData.region as RegionId) ?? null;
  };
  let downAt: { x: number; y: number } | null = null; let movePending: PointerEvent | null = null;
  const onDown = (e: PointerEvent) => { downAt = { x: e.clientX, y: e.clientY }; controls.autoRotate = false; };
  const onUp = (e: PointerEvent) => {
    if (downAt && Math.hypot(e.clientX - downAt.x, e.clientY - downAt.y) < 6) { const id = pick(e); if (id) o.onSelect?.(id); }
    downAt = null;
  };
  const onMove = (e: PointerEvent) => { if (e.pointerType === 'mouse') movePending = e; };
  const onLeave = () => { movePending = null; if (hovered) { hovered = null; paint(); o.onHover?.(null); canvas.style.cursor = ''; } };
  canvas.addEventListener('pointerdown', onDown); canvas.addEventListener('pointerup', onUp);
  canvas.addEventListener('pointermove', onMove); canvas.addEventListener('pointerleave', onLeave);

  // size
  const resize = () => {
    const w = canvas.clientWidth, h = canvas.clientHeight; if (!w || !h) return;
    const overlap = Math.max(0, Math.min(w * 0.6, o.getOverlap?.() ?? 0));
    renderer.setSize(w, h, false); camera.aspect = w / h;
    // shift the projection centre left by overlap/2 so the model is centred in the uncovered part of the canvas
    if (overlap > 0) camera.setViewOffset(w + overlap, h, overlap, 0, w, h); else camera.clearViewOffset();
    camera.updateProjectionMatrix();
    const next = fitDistance(w, h, overlap);
    if (Math.abs(next - home) > 1e-3) {
      camera.position.setLength(camera.position.length() * (next / home));
      if (fly) { fly.d0 *= next / home; fly.d1 *= next / home; }
      home = next;
    }
    controls.minDistance = home * 0.55; controls.maxDistance = home * 1.6;
    dirty = true;
  };
  const ro = new ResizeObserver(resize); ro.observe(canvas); resize();

  // render loop only while visible
  let raf = 0, visible = true, last = performance.now();
  const slowCheck = { n: 0, sum: 0, prev: 0 };
  const io = new IntersectionObserver(([en]) => { visible = en.isIntersecting; if (visible && !raf) raf = requestAnimationFrame(tick); }, { threshold: 0 });
  io.observe(canvas);
  function tick(now: number) {
    raf = 0; const dt = Math.min(0.05, (now - last) / 1000); last = now;
    if (movePending && !downAt) {
      const id = pick(movePending); movePending = null;
      if (id !== hovered) { hovered = id; paint(); o.onHover?.(id); canvas.style.cursor = id ? 'pointer' : ''; }
    }
    if (fly) {
      const t = Math.min(1, (now - fly.t0) / fly.ms), e = t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
      const dir = fly.from.clone().lerp(fly.to, e).normalize();
      camera.position.copy(dir.multiplyScalar(fly.d0 + (fly.d1 - fly.d0) * e));
      if (t >= 1) fly = null;
    }
    let fading = false;
    mats.forEach((m, k) => {
      const g = target.get(k)!, d = g - m.emissiveIntensity;
      if (Math.abs(d) > 0.002) { m.emissiveIntensity += d * Math.min(1, dt * 10); fading = true; } else m.emissiveIntensity = g;
    });
    const moved = controls.update(dt);
    if (moved || fading || fly || dirty) {
      renderer.render(scene, camera); dirty = false;
      // watchdog: if continuous rotation runs below ~20 fps (software WebGL, weak GPU), stop it to keep the page responsive
      if (controls.autoRotate && slowCheck.n < 45) {
        slowCheck.n++; if (slowCheck.n > 5) slowCheck.sum += now - slowCheck.prev; slowCheck.prev = now;
        if (slowCheck.n === 45 && slowCheck.sum / 39 > 50) { controls.autoRotate = false; o.onSlow?.(); }
      }
    }
    if (visible && !document.hidden) raf = requestAnimationFrame(tick);
  }
  const onVis = () => { if (!document.hidden && visible && !raf) { last = performance.now(); raf = requestAnimationFrame(tick); } };
  document.addEventListener('visibilitychange', onVis);
  raf = requestAnimationFrame(tick);

  return {
    select(id, view) { selected = id; paint(); if (id && view) { controls.autoRotate = false; flyTo(new THREE.Vector3(...view), home); } },
    reset() { selected = null; paint(); flyTo(HOME, home); controls.autoRotate = !o.reducedMotion; },
    rotate(dA, dP) {
      controls.autoRotate = false;
      const s = new THREE.Spherical().setFromVector3(camera.position);
      s.theta += dA; s.phi = Math.min(Math.PI - 0.15, Math.max(0.15, s.phi + dP)); camera.position.setFromSpherical(s); dirty = true;
    },
    zoom(f) { const d = Math.min(controls.maxDistance, Math.max(controls.minDistance, camera.position.length() * f)); camera.position.setLength(d); dirty = true; },
    setAutoRotate(on) { controls.autoRotate = on && !o.reducedMotion; },
    dispose() {
      cancelAnimationFrame(raf); raf = 0; io.disconnect(); ro.disconnect();
      document.removeEventListener('visibilitychange', onVis);
      canvas.removeEventListener('pointerdown', onDown); canvas.removeEventListener('pointerup', onUp);
      canvas.removeEventListener('pointermove', onMove); canvas.removeEventListener('pointerleave', onLeave);
      controls.dispose();
      root.traverse((obj) => { const m = obj as THREE.Mesh; if (m.isMesh) { m.geometry.dispose(); (m.material as THREE.Material).dispose(); } });
      env.dispose(); pmrem.dispose(); renderer.dispose(); renderer.forceContextLoss();
    },
  };
}
