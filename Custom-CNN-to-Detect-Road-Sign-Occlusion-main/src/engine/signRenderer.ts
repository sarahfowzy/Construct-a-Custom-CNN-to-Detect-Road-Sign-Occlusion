import type {
  GeneratedSample,
  OccluderType,
  RenderSampleOptions,
  SignClassDef,
} from '../types/perception';

export const GTSRB_CLASSES: SignClassDef[] = [
  { id: 0, gtsrbClassId: 1, code: 'VZ 274-30', name: 'Speed Limit 30', category: 'Prohibitory', shape: 'circle' },
  { id: 1, gtsrbClassId: 2, code: 'VZ 274-50', name: 'Speed Limit 50', category: 'Prohibitory', shape: 'circle' },
  { id: 2, gtsrbClassId: 5, code: 'VZ 274-80', name: 'Speed Limit 80', category: 'Prohibitory', shape: 'circle' },
  { id: 3, gtsrbClassId: 7, code: 'VZ 274-100', name: 'Speed Limit 100', category: 'Prohibitory', shape: 'circle' },
  { id: 4, gtsrbClassId: 14, code: 'VZ 206', name: 'Stop', category: 'Priority', shape: 'octagon' },
  { id: 5, gtsrbClassId: 13, code: 'VZ 205', name: 'Yield', category: 'Priority', shape: 'triangle-down' },
  { id: 6, gtsrbClassId: 17, code: 'VZ 267', name: 'No Entry', category: 'Prohibitory', shape: 'circle' },
  { id: 7, gtsrbClassId: 12, code: 'VZ 306', name: 'Priority Road', category: 'Priority', shape: 'diamond' },
  { id: 8, gtsrbClassId: 38, code: 'VZ 222-20', name: 'Keep Right', category: 'Mandatory', shape: 'circle' },
  { id: 9, gtsrbClassId: 25, code: 'VZ 123', name: 'Road Work', category: 'Danger', shape: 'triangle-up' },
  { id: 10, gtsrbClassId: 23, code: 'VZ 114', name: 'Slippery Road', category: 'Danger', shape: 'triangle-up' },
  { id: 11, gtsrbClassId: 27, code: 'VZ 133', name: 'Pedestrian Crossing', category: 'Danger', shape: 'triangle-up' },
];

export const CNN_INPUT_SIZE = 32;

// Deterministic PRNG (Mulberry32) so dataset generation is reproducible when seeded
export function createRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function drawPolygon(ctx: CanvasRenderingContext2D, points: [number, number][]): void {
  ctx.beginPath();
  points.forEach(([x, y], idx) => {
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.closePath();
}

function drawRoundedTriangle(
  ctx: CanvasRenderingContext2D,
  cx: number,
  cy: number,
  radius: number,
  pointDown: boolean
): void {
  const dir = pointDown ? 1 : -1;
  const p1: [number, number] = [cx, cy + dir * radius];
  const p2: [number, number] = [cx - radius * 0.92, cy - dir * radius * 0.62];
  const p3: [number, number] = [cx + radius * 0.92, cy - dir * radius * 0.62];
  drawPolygon(ctx, [p1, p2, p3]);
}

function drawOctagon(ctx: CanvasRenderingContext2D, cx: number, cy: number, radius: number): void {
  const pts: [number, number][] = [];
  for (let i = 0; i < 8; i++) {
    const angle = (Math.PI / 8) + (i * Math.PI) / 4;
    pts.push([cx + radius * Math.cos(angle), cy + radius * Math.sin(angle)]);
  }
  drawPolygon(ctx, pts);
}

function drawDiamond(ctx: CanvasRenderingContext2D, cx: number, cy: number, radius: number): void {
  drawPolygon(ctx, [
    [cx, cy - radius],
    [cx + radius, cy],
    [cx, cy + radius],
    [cx - radius, cy],
  ]);
}

/**
 * Draws the clean road sign geometry onto a canvas context (centered at cx, cy with scale s).
 */
export function drawSignGeometry(
  ctx: CanvasRenderingContext2D,
  classIndex: number,
  cx: number,
  cy: number,
  s: number
): void {
  const def = GTSRB_CLASSES[classIndex] ?? GTSRB_CLASSES[0];
  const r = s * 0.41;

  ctx.save();
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';

  if (def.id >= 0 && def.id <= 3) {
    // Speed limits: 30, 50, 80, 100
    const labels = ['30', '50', '80', '100'];
    const label = labels[def.id];
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.fillStyle = '#f8fafc';
    ctx.fill();
    ctx.lineWidth = r * 0.24;
    ctx.strokeStyle = '#c81e1e';
    ctx.stroke();

    ctx.fillStyle = '#111827';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    const fontSize = label.length === 3 ? r * 0.68 : r * 0.85;
    ctx.font = `700 ${fontSize}px "IBM Plex Sans", sans-serif`;
    ctx.fillText(label, cx, cy + r * 0.04);
  } else if (def.id === 4) {
    // STOP
    drawOctagon(ctx, cx, cy, r * 1.04);
    ctx.fillStyle = '#f8fafc';
    ctx.fill();
    drawOctagon(ctx, cx, cy, r * 0.94);
    ctx.fillStyle = '#b91c1c';
    ctx.fill();

    ctx.fillStyle = '#ffffff';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.font = `700 ${r * 0.56}px "IBM Plex Sans", sans-serif`;
    ctx.fillText('STOP', cx, cy + r * 0.03);
  } else if (def.id === 5) {
    // YIELD (inverted triangle)
    drawRoundedTriangle(ctx, cx, cy - r * 0.08, r * 1.06, true);
    ctx.fillStyle = '#f8fafc';
    ctx.fill();
    ctx.lineWidth = r * 0.22;
    ctx.strokeStyle = '#c81e1e';
    ctx.stroke();
  } else if (def.id === 6) {
    // NO ENTRY
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.fillStyle = '#c81e1e';
    ctx.fill();
    ctx.fillStyle = '#f8fafc';
    ctx.fillRect(cx - r * 0.68, cy - r * 0.16, r * 1.36, r * 0.32);
  } else if (def.id === 7) {
    // PRIORITY ROAD (yellow diamond inside white diamond)
    drawDiamond(ctx, cx, cy, r * 1.05);
    ctx.fillStyle = '#f8fafc';
    ctx.fill();
    ctx.lineWidth = r * 0.08;
    ctx.strokeStyle = '#1e293b';
    ctx.stroke();

    drawDiamond(ctx, cx, cy, r * 0.66);
    ctx.fillStyle = '#eab308';
    ctx.fill();
  } else if (def.id === 8) {
    // KEEP RIGHT (blue circle + white diagonal arrow down-right)
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.fillStyle = '#1d4ed8';
    ctx.fill();
    ctx.lineWidth = r * 0.08;
    ctx.strokeStyle = '#f8fafc';
    ctx.stroke();

    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(Math.PI / 4);
    ctx.strokeStyle = '#ffffff';
    ctx.fillStyle = '#ffffff';
    ctx.lineWidth = r * 0.18;
    ctx.beginPath();
    ctx.moveTo(-r * 0.45, 0);
    ctx.lineTo(r * 0.36, 0);
    ctx.stroke();
    drawPolygon(ctx, [
      [r * 0.52, 0],
      [r * 0.14, -r * 0.28],
      [r * 0.14, r * 0.28],
    ]);
    ctx.fill();
    ctx.restore();
  } else {
    // Warning triangles (9: Road Work, 10: Slippery Road, 11: Pedestrian Crossing)
    drawRoundedTriangle(ctx, cx, cy + r * 0.14, r * 1.08, false);
    ctx.fillStyle = '#f8fafc';
    ctx.fill();
    ctx.lineWidth = r * 0.21;
    ctx.strokeStyle = '#c81e1e';
    ctx.stroke();

    ctx.fillStyle = '#111827';
    ctx.strokeStyle = '#111827';
    if (def.id === 9) {
      // Road work: worker + dirt pile
      ctx.beginPath();
      ctx.arc(cx - r * 0.14, cy - r * 0.08, r * 0.1, 0, Math.PI * 2);
      ctx.fill();
      ctx.lineWidth = r * 0.09;
      ctx.beginPath();
      ctx.moveTo(cx - r * 0.14, cy + r * 0.02);
      ctx.lineTo(cx - r * 0.16, cy + r * 0.35);
      ctx.moveTo(cx - r * 0.14, cy + r * 0.12);
      ctx.lineTo(cx + r * 0.12, cy + r * 0.28);
      ctx.stroke();
      drawPolygon(ctx, [
        [cx - r * 0.02, cy + r * 0.42],
        [cx + r * 0.42, cy + r * 0.42],
        [cx + r * 0.24, cy + r * 0.18],
      ]);
      ctx.fill();
    } else if (def.id === 10) {
      // Slippery road: car + crossed skid marks
      ctx.fillRect(cx - r * 0.24, cy - r * 0.12, r * 0.48, r * 0.2);
      ctx.fillRect(cx - r * 0.16, cy - r * 0.24, r * 0.32, r * 0.14);
      ctx.lineWidth = r * 0.08;
      ctx.beginPath();
      ctx.moveTo(cx - r * 0.22, cy + r * 0.14);
      ctx.bezierCurveTo(cx + r * 0.22, cy + r * 0.24, cx - r * 0.25, cy + r * 0.36, cx + r * 0.16, cy + r * 0.45);
      ctx.moveTo(cx + r * 0.2, cy + r * 0.14);
      ctx.bezierCurveTo(cx - r * 0.22, cy + r * 0.24, cx + r * 0.25, cy + r * 0.36, cx - r * 0.16, cy + r * 0.45);
      ctx.stroke();
    } else {
      // Pedestrian crossing
      ctx.beginPath();
      ctx.arc(cx + r * 0.03, cy - r * 0.16, r * 0.09, 0, Math.PI * 2);
      ctx.fill();
      ctx.lineWidth = r * 0.09;
      ctx.beginPath();
      ctx.moveTo(cx + r * 0.03, cy - r * 0.05);
      ctx.lineTo(cx, cy + r * 0.18);
      ctx.lineTo(cx - r * 0.16, cy + r * 0.42);
      ctx.moveTo(cx, cy + r * 0.18);
      ctx.lineTo(cx + r * 0.18, cy + r * 0.42);
      ctx.moveTo(cx + r * 0.02, cy + r * 0.02);
      ctx.lineTo(cx - r * 0.18, cy + r * 0.14);
      ctx.moveTo(cx + r * 0.02, cy + r * 0.02);
      ctx.lineTo(cx + r * 0.2, cy + r * 0.12);
      ctx.stroke();
    }
  }

  ctx.restore();
}

/**
 * Draws realistic road environment background behind the sign (sky, trees, building, post).
 */
function drawStreetBackground(ctx: CanvasRenderingContext2D, s: number, rng: () => number): void {
  const skyTone = rng();
  const grad = ctx.createLinearGradient(0, 0, 0, s);
  if (skyTone < 0.35) {
    // Overcast cool sky + asphalt/hedgerow lower band
    grad.addColorStop(0, '#94a3b8');
    grad.addColorStop(0.55, '#cbd5e1');
    grad.addColorStop(1, '#475569');
  } else if (skyTone < 0.7) {
    // Daylight blue sky + roadside foliage
    grad.addColorStop(0, '#60a5fa');
    grad.addColorStop(0.55, '#bae6fd');
    grad.addColorStop(1, '#3f6212');
  } else {
    // Dusk / urban concrete tone
    grad.addColorStop(0, '#64748b');
    grad.addColorStop(0.5, '#94a3b8');
    grad.addColorStop(1, '#334155');
  }
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, s, s);

  // Subtle metallic mounting post
  ctx.fillStyle = '#64748b';
  ctx.fillRect(s * 0.47, s * 0.52, s * 0.06, s * 0.48);

  // Subtle background bokeh blobs so CNN must localize sign edges
  for (let i = 0; i < 4; i++) {
    ctx.fillStyle = `rgba(${Math.floor(40 + rng() * 120)}, ${Math.floor(50 + rng() * 120)}, ${Math.floor(
      40 + rng() * 100
    )}, 0.18)`;
    ctx.beginPath();
    ctx.arc(rng() * s, rng() * s, s * (0.08 + rng() * 0.14), 0, Math.PI * 2);
    ctx.fill();
  }
}

function drawLeafOccluder(
  ctx: CanvasRenderingContext2D,
  s: number,
  rng: () => number,
  scaleFactor: number
): void {
  const cx = s * (0.2 + rng() * 0.6);
  const cy = s * (0.2 + rng() * 0.6);
  const len = s * (0.22 + rng() * 0.22) * scaleFactor;
  const wid = len * (0.42 + rng() * 0.22);
  const angle = rng() * Math.PI * 2;

  const leafColors = ['#15803d', '#166534', '#3f6212', '#4d7c0f', '#a16207', '#9a3412'];
  const baseColor = leafColors[Math.floor(rng() * leafColors.length)];

  ctx.save();
  ctx.translate(cx, cy);
  ctx.rotate(angle);

  // Drop shadow for realism
  ctx.fillStyle = 'rgba(15, 23, 42, 0.28)';
  ctx.beginPath();
  ctx.ellipse(2, 2, len, wid, 0, 0, Math.PI * 2);
  ctx.fill();

  // Leaf silhouette
  ctx.fillStyle = baseColor;
  ctx.beginPath();
  ctx.moveTo(-len, 0);
  ctx.quadraticCurveTo(-len * 0.2, -wid * 1.15, len, 0);
  ctx.quadraticCurveTo(-len * 0.2, wid * 1.15, -len, 0);
  ctx.closePath();
  ctx.fill();

  // Midrib vein
  ctx.strokeStyle = 'rgba(255,255,255,0.22)';
  ctx.lineWidth = Math.max(1, s * 0.012);
  ctx.beginPath();
  ctx.moveTo(-len * 0.9, 0);
  ctx.lineTo(len * 0.85, 0);
  ctx.stroke();

  ctx.restore();
}

function drawMudOccluder(
  ctx: CanvasRenderingContext2D,
  s: number,
  rng: () => number,
  scaleFactor: number
): void {
  const cx = s * (0.2 + rng() * 0.6);
  const cy = s * (0.2 + rng() * 0.6);
  const baseR = s * (0.14 + rng() * 0.16) * scaleFactor;
  const mudColors = ['#451a03', '#78350f', '#57534e', '#3f2e21'];
  const color = mudColors[Math.floor(rng() * mudColors.length)];

  ctx.save();
  ctx.fillStyle = color;
  // Irregular organic mud blob
  ctx.beginPath();
  const lobes = 10;
  for (let i = 0; i <= lobes; i++) {
    const a = (i / lobes) * Math.PI * 2;
    const rad = baseR * (0.65 + rng() * 0.65);
    const x = cx + Math.cos(a) * rad;
    const y = cy + Math.sin(a) * rad;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.closePath();
  ctx.fill();

  // Splatter droplets around blob
  const drops = 8 + Math.floor(rng() * 10);
  for (let d = 0; d < drops; d++) {
    const a = rng() * Math.PI * 2;
    const dist = baseR * (0.9 + rng() * 1.1);
    const dr = baseR * (0.08 + rng() * 0.16);
    ctx.beginPath();
    ctx.arc(cx + Math.cos(a) * dist, cy + Math.sin(a) * dist, dr, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
}

function drawGraffitiOccluder(
  ctx: CanvasRenderingContext2D,
  s: number,
  rng: () => number,
  scaleFactor: number
): void {
  const sprayPalette = ['#db2777', '#0284c7', '#18181b', '#ea580c', '#65a30d', '#7c3aed'];
  const color = sprayPalette[Math.floor(rng() * sprayPalette.length)];
  const x0 = s * (0.15 + rng() * 0.7);
  const y0 = s * (0.15 + rng() * 0.7);
  const x1 = s * (0.15 + rng() * 0.7);
  const y1 = s * (0.15 + rng() * 0.7);
  const cx = s * (0.2 + rng() * 0.6);
  const cy = s * (0.2 + rng() * 0.6);

  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = s * (0.065 + rng() * 0.055) * scaleFactor;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.beginPath();
  ctx.moveTo(x0, y0);
  ctx.quadraticCurveTo(cx, cy, x1, y1);
  ctx.stroke();

  // Spray mist dots along stroke
  ctx.fillStyle = color;
  for (let i = 0; i < 18; i++) {
    const t = rng();
    const px = (1 - t) * (1 - t) * x0 + 2 * (1 - t) * t * cx + t * t * x1;
    const py = (1 - t) * (1 - t) * y0 + 2 * (1 - t) * t * cy + t * t * y1;
    const jitter = s * 0.07 * scaleFactor;
    ctx.globalAlpha = 0.35 + rng() * 0.55;
    ctx.beginPath();
    ctx.arc(px + (rng() - 0.5) * jitter, py + (rng() - 0.5) * jitter, s * 0.015 * scaleFactor, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
}

export function applyOccluderStamp(
  ctx: CanvasRenderingContext2D,
  occluderType: Exclude<OccluderType, 'none'>,
  s: number,
  rng: () => number,
  scaleFactor = 1
): void {
  const chosen: Exclude<OccluderType, 'none' | 'mixed'> =
    occluderType === 'mixed'
      ? (['leaves', 'mud', 'graffiti'] as const)[Math.floor(rng() * 3)]
      : occluderType;

  if (chosen === 'leaves') drawLeafOccluder(ctx, s, rng, scaleFactor);
  else if (chosen === 'mud') drawMudOccluder(ctx, s, rng, scaleFactor);
  else drawGraffitiOccluder(ctx, s, rng, scaleFactor);
}

/**
 * Downsamples an HTMLCanvasElement to 32x32 RGB Float32Array normalized [0, 1].
 */
export function canvasToNormalizedTensorArray(sourceCanvas: HTMLCanvasElement): Float32Array {
  const small = document.createElement('canvas');
  small.width = CNN_INPUT_SIZE;
  small.height = CNN_INPUT_SIZE;
  const sCtx = small.getContext('2d')!;
  sCtx.drawImage(sourceCanvas, 0, 0, CNN_INPUT_SIZE, CNN_INPUT_SIZE);
  const { data } = sCtx.getImageData(0, 0, CNN_INPUT_SIZE, CNN_INPUT_SIZE);
  const out = new Float32Array(CNN_INPUT_SIZE * CNN_INPUT_SIZE * 3);
  for (let i = 0, p = 0; i < data.length; i += 4, p += 3) {
    out[p] = data[i] / 255;
    out[p + 1] = data[i + 1] / 255;
    out[p + 2] = data[i + 2] / 255;
  }
  return out;
}

/**
 * Generates a realistic GTSRB-style sign sample with optional synthetic occlusion and
 * computes the exact pixel-level ground-truth occlusion coverage ratio.
 */
export function renderTrafficSignSample(
  options: RenderSampleOptions,
  split: 'train' | 'val' = 'train',
  sampleId = 'sample'
): GeneratedSample {
  const size = options.size ?? 128;
  const rng = createRng(options.seed ?? Math.floor(Math.random() * 1e9));
  const def = GTSRB_CLASSES[options.classIndex] ?? GTSRB_CLASSES[0];
  const occThreshold = options.occlusionThreshold ?? 0.15;

  // 1. Render background + clean sign onto base canvas
  const baseCanvas = document.createElement('canvas');
  baseCanvas.width = size;
  baseCanvas.height = size;
  const bCtx = baseCanvas.getContext('2d')!;

  drawStreetBackground(bCtx, size, rng);

  // Geometric jitter (rotation + slight scale/translation)
  const tilt = (options.perspectiveJitter ?? 0.35) * 0.24;
  const rot = (rng() - 0.5) * tilt;
  const scale = 0.92 + rng() * 0.16;
  const tx = (rng() - 0.5) * size * 0.06;
  const ty = (rng() - 0.5) * size * 0.06;

  // Also track exact sign foreground mask on a dedicated mask canvas
  const signMaskCanvas = document.createElement('canvas');
  signMaskCanvas.width = size;
  signMaskCanvas.height = size;
  const mCtx = signMaskCanvas.getContext('2d')!;

  const applyTransform = (ctx: CanvasRenderingContext2D) => {
    ctx.translate(size / 2 + tx, size / 2 + ty);
    ctx.rotate(rot);
    ctx.scale(scale, scale);
    ctx.translate(-size / 2, -size / 2);
  };

  bCtx.save();
  applyTransform(bCtx);
  drawSignGeometry(bCtx, options.classIndex, size / 2, size / 2, size);
  bCtx.restore();

  mCtx.save();
  applyTransform(mCtx);
  drawSignGeometry(mCtx, options.classIndex, size / 2, size / 2, size);
  mCtx.restore();

  // 2. Render synthetic occluders onto an isolated occluder layer so we know exact occluded pixels
  const occLayerCanvas = document.createElement('canvas');
  occLayerCanvas.width = size;
  occLayerCanvas.height = size;
  const oCtx = occLayerCanvas.getContext('2d')!;

  if (options.occluderType !== 'none' && options.targetCoverage > 0.01) {
    const numStamps = Math.max(1, Math.round(1 + options.targetCoverage * 7));
    const scaleFactor = 0.65 + options.targetCoverage * 0.85;
    for (let i = 0; i < numStamps; i++) {
      applyOccluderStamp(oCtx, options.occluderType, size, rng, scaleFactor);
    }
  }

  // Composite occluder onto base image
  bCtx.drawImage(occLayerCanvas, 0, 0);

  // 3. Photometric jitter (brightness & mild sensor noise)
  const brightJitter = options.brightnessJitter ?? 0.2;
  const bDelta = (rng() - 0.5) * 2 * brightJitter * 42;
  const noiseAmp = (options.noiseLevel ?? 0.15) * 18;
  const finalImg = bCtx.getImageData(0, 0, size, size);
  const pixels = finalImg.data;
  for (let i = 0; i < pixels.length; i += 4) {
    const n = noiseAmp > 0 ? (rng() - 0.5) * noiseAmp : 0;
    pixels[i] = Math.max(0, Math.min(255, pixels[i] + bDelta + n));
    pixels[i + 1] = Math.max(0, Math.min(255, pixels[i + 1] + bDelta + n));
    pixels[i + 2] = Math.max(0, Math.min(255, pixels[i + 2] + bDelta + n));
  }
  bCtx.putImageData(finalImg, 0, 0);

  // 4. Compute exact occlusion ratio over sign foreground mask
  const signMaskData = mCtx.getImageData(0, 0, size, size).data;
  const occMaskData = oCtx.getImageData(0, 0, size, size).data;

  const overlayCanvas = document.createElement('canvas');
  overlayCanvas.width = size;
  overlayCanvas.height = size;
  const ovCtx = overlayCanvas.getContext('2d')!;
  ovCtx.drawImage(baseCanvas, 0, 0);
  const ovImg = ovCtx.getImageData(0, 0, size, size);
  const ovData = ovImg.data;

  let signForegroundPixels = 0;
  let occludedForegroundPixels = 0;

  for (let i = 0; i < signMaskData.length; i += 4) {
    const isSign = signMaskData[i + 3] > 128;
    if (isSign) {
      signForegroundPixels++;
      const isOcc = occMaskData[i + 3] > 60;
      if (isOcc) {
        occludedForegroundPixels++;
        // Tint occluded foreground pixels in amber/rose diagnostic overlay
        ovData[i] = Math.min(255, Math.round(ovData[i] * 0.45 + 225 * 0.55));
        ovData[i + 1] = Math.round(ovData[i + 1] * 0.45 + 29 * 0.55);
        ovData[i + 2] = Math.round(ovData[i + 2] * 0.45 + 72 * 0.55);
      } else {
        // Subtle cyan outline highlight on visible sign region
        ovData[i] = Math.round(ovData[i] * 0.8 + 14 * 0.2);
        ovData[i + 1] = Math.min(255, Math.round(ovData[i + 1] * 0.8 + 165 * 0.2));
        ovData[i + 2] = Math.min(255, Math.round(ovData[i + 2] * 0.8 + 233 * 0.2));
      }
    }
  }
  ovCtx.putImageData(ovImg, 0, 0);

  const occlusionRatio =
    signForegroundPixels > 0 ? occludedForegroundPixels / signForegroundPixels : 0;

  return {
    id: sampleId,
    split,
    classIndex: options.classIndex,
    className: def.name,
    classCode: def.code,
    occluderType: occlusionRatio < 0.02 ? 'none' : options.occluderType,
    occlusionRatio,
    isOccluded: occlusionRatio >= occThreshold,
    previewDataUrl: baseCanvas.toDataURL('image/png'),
    maskOverlayDataUrl: overlayCanvas.toDataURL('image/png'),
    tensorPixels: canvasToNormalizedTensorArray(baseCanvas),
  };
}

/**
 * Generates a balanced dataset split (50% clean/lightly-perturbed, 50% occluded across leaves, mud, graffiti, mixed).
 */
export function generateSyntheticGtsrbSplit(
  count: number,
  split: 'train' | 'val',
  occlusionThreshold: number,
  baseSeed: number
): GeneratedSample[] {
  const samples: GeneratedSample[] = [];
  const occluders: Exclude<OccluderType, 'none'>[] = ['leaves', 'mud', 'graffiti', 'mixed'];

  for (let i = 0; i < count; i++) {
    const seed = baseSeed + i * 7919 + (split === 'val' ? 104729 : 0);
    const rng = createRng(seed);
    const classIndex = i % GTSRB_CLASSES.length;
    const shouldOcclude = i % 2 === 1;
    const occluderType: OccluderType = shouldOcclude
      ? occluders[Math.floor(rng() * occluders.length)]
      : 'none';
    const targetCoverage = shouldOcclude ? 0.22 + rng() * 0.52 : 0;

    samples.push(
      renderTrafficSignSample(
        {
          classIndex,
          occluderType,
          targetCoverage,
          seed,
          size: 96,
          perspectiveJitter: 0.45,
          brightnessJitter: 0.25,
          noiseLevel: 0.18,
          occlusionThreshold,
        },
        split,
        `${split}-${i}`
      )
    );
  }

  return samples;
}
