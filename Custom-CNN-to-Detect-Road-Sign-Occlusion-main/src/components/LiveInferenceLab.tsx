import React, { useCallback, useEffect, useRef, useState } from 'react';
import * as tf from '@tensorflow/tfjs';
import { Brush, Upload, Eraser, Sparkles, ShieldAlert, CheckCircle2 } from 'lucide-react';
import type { LiveInspectionResult, OccluderType } from '../types/perception';
import { GTSRB_CLASSES, applyOccluderStamp, createRng, drawSignGeometry } from '../engine/signRenderer';
import { inspectCanvasWithModel } from '../engine/cnnModel';

interface LiveInferenceLabProps {
  model: tf.LayersModel | null;
  hasTrained: boolean;
  decisionThreshold: number;
  initialSignClass?: number;
  onRequestTrain: () => void;
}

export const LiveInferenceLab: React.FC<LiveInferenceLabProps> = ({
  model,
  hasTrained,
  decisionThreshold,
  initialSignClass,
  onRequestTrain,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const [selectedClass, setSelectedClass] = useState<number>(initialSignClass ?? 4);
  const [brushMode, setBrushMode] = useState<Exclude<OccluderType, 'none' | 'mixed'>>('leaves');
  const [autoOccluder, setAutoOccluder] = useState<OccluderType>('none');
  const [autoCoverage, setAutoCoverage] = useState<number>(0.45);
  const [uploadedImg, setUploadedImg] = useState<HTMLImageElement | null>(null);
  const [isDrawing, setIsDrawing] = useState(false);
  const [result, setResult] = useState<LiveInspectionResult | null>(null);
  const [showSaliency, setShowSaliency] = useState(true);

  useEffect(() => {
    if (initialSignClass !== undefined) {
      setSelectedClass(initialSignClass);
    }
  }, [initialSignClass]);

  const runInference = useCallback(async () => {
    if (!model || !canvasRef.current) return;
    const res = await inspectCanvasWithModel(model, canvasRef.current);
    setResult(res);
  }, [model]);

  const redrawBaseCanvas = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const s = canvas.width;
    ctx.clearRect(0, 0, s, s);

    if (uploadedImg) {
      ctx.drawImage(uploadedImg, 0, 0, s, s);
    } else {
      // Street environment backdrop
      const grad = ctx.createLinearGradient(0, 0, 0, s);
      grad.addColorStop(0, '#7dd3fc');
      grad.addColorStop(0.55, '#cbd5e1');
      grad.addColorStop(1, '#475569');
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, s, s);

      ctx.fillStyle = '#64748b';
      ctx.fillRect(s * 0.47, s * 0.55, s * 0.06, s * 0.45);

      drawSignGeometry(ctx, selectedClass, s / 2, s / 2, s);
    }

    if (autoOccluder !== 'none' && autoCoverage > 0.02) {
      const rng = createRng(selectedClass * 97 + Math.round(autoCoverage * 1000) + 19);
      const stamps = Math.max(1, Math.round(1 + autoCoverage * 6));
      for (let i = 0; i < stamps; i++) {
        applyOccluderStamp(ctx, autoOccluder, s, rng, 0.65 + autoCoverage * 0.8);
      }
    }

    runInference();
  }, [selectedClass, autoOccluder, autoCoverage, uploadedImg, runInference]);

  useEffect(() => {
    redrawBaseCanvas();
  }, [redrawBaseCanvas]);

  const stampBrushAt = (clientX: number, clientY: number) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const rect = canvas.getBoundingClientRect();
    const x = ((clientX - rect.left) / rect.width) * canvas.width;
    const y = ((clientY - rect.top) / rect.height) * canvas.height;
    const rng = createRng(Math.round(x * 31 + y * 17 + performance.now()));

    ctx.save();
    if (brushMode === 'leaves') {
      const colors = ['#15803d', '#166534', '#3f6212', '#a16207'];
      ctx.fillStyle = colors[Math.floor(rng() * colors.length)];
      ctx.translate(x, y);
      ctx.rotate(rng() * Math.PI);
      ctx.beginPath();
      ctx.ellipse(0, 0, 22, 10, 0, 0, Math.PI * 2);
      ctx.fill();
    } else if (brushMode === 'mud') {
      ctx.fillStyle = rng() > 0.5 ? '#451a03' : '#78350f';
      ctx.beginPath();
      ctx.arc(x, y, 13 + rng() * 6, 0, Math.PI * 2);
      ctx.fill();
      for (let i = 0; i < 4; i++) {
        ctx.beginPath();
        ctx.arc(x + (rng() - 0.5) * 26, y + (rng() - 0.5) * 26, 2 + rng() * 3, 0, Math.PI * 2);
        ctx.fill();
      }
    } else {
      ctx.fillStyle = rng() > 0.5 ? '#db2777' : '#0284c7';
      ctx.beginPath();
      ctx.arc(x, y, 10, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  };

  const handleUploadImage = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      setUploadedImg(img);
      URL.revokeObjectURL(url);
    };
    img.src = url;
  };

  const isOccludedPred = result ? result.occlusionProb >= decisionThreshold : false;

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
      {/* Left Interactive Sign & Occlusion Brush Controls */}
      <aside className="lg:col-span-5 bg-white border border-slate-200 rounded-lg p-5 space-y-5">
        <div className="flex items-start justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              04. Live Occlusion Stress-Test Canvas
            </h2>
            <p className="mt-1 text-xs text-slate-600 leading-relaxed">
              Paint leaves, mud, or graffiti directly over the sign or upload a real traffic sign
              photo to test dual-head predictions.
            </p>
          </div>
        </div>

        {/* Interactive Canvas */}
        <div className="flex flex-col items-center">
          <div className="relative w-64 h-64 rounded-md overflow-hidden border border-slate-300 bg-slate-100">
            <canvas
              ref={canvasRef}
              width={256}
              height={256}
              className="w-full h-full cursor-crosshair touch-none"
              onPointerDown={(e) => {
                setIsDrawing(true);
                stampBrushAt(e.clientX, e.clientY);
                runInference();
              }}
              onPointerMove={(e) => {
                if (!isDrawing) return;
                stampBrushAt(e.clientX, e.clientY);
              }}
              onPointerUp={() => {
                if (isDrawing) {
                  setIsDrawing(false);
                  runInference();
                }
              }}
              onPointerLeave={() => {
                if (isDrawing) {
                  setIsDrawing(false);
                  runInference();
                }
              }}
            />
            {showSaliency && result?.saliencyDataUrl && (
              <img
                src={result.saliencyDataUrl}
                alt="Gradient saliency overlay"
                referrerPolicy="no-referrer"
                className="pointer-events-none absolute inset-0 w-full h-full object-cover opacity-55 mix-blend-multiply"
              />
            )}
          </div>

          <div className="mt-3 flex flex-wrap items-center justify-center gap-2">
            <button
              type="button"
              onClick={() => {
                setUploadedImg(null);
                setAutoOccluder('none');
                redrawBaseCanvas();
              }}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 hover:bg-slate-50 rounded"
            >
              <Eraser className="w-3.5 h-3.5" />
              Clear Occlusion
            </button>
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 hover:bg-slate-50 rounded"
            >
              <Upload className="w-3.5 h-3.5" />
              Upload Photo
            </button>
            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              onChange={handleUploadImage}
              className="hidden"
            />
            <button
              type="button"
              onClick={() => setShowSaliency((s) => !s)}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded border transition-colors ${
                showSaliency
                  ? 'bg-sky-50 border-sky-200 text-sky-800'
                  : 'bg-white border-slate-200 text-slate-700'
              }`}
            >
              <Sparkles className="w-3.5 h-3.5" />
              Saliency Map
            </button>
          </div>
        </div>

        {/* Brush & Sign Controls */}
        <div className="pt-4 border-t border-slate-100 space-y-4 text-xs">
          <div>
            <label className="block font-medium text-slate-700 mb-1.5">
              Paint Brush Occluder (Drag on Canvas)
            </label>
            <div className="grid grid-cols-3 gap-1 p-1 bg-slate-100 rounded-md">
              {(
                [
                  { id: 'leaves', label: 'Leaves' },
                  { id: 'mud', label: 'Mud' },
                  { id: 'graffiti', label: 'Graffiti' },
                ] as const
              ).map((b) => (
                <button
                  key={b.id}
                  type="button"
                  onClick={() => setBrushMode(b.id)}
                  className={`inline-flex items-center justify-center gap-1.5 py-1.5 font-medium rounded transition-colors ${
                    brushMode === b.id
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  <Brush className="w-3 h-3" />
                  {b.label}
                </button>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="block font-medium text-slate-700 mb-1">Base Sign Class</label>
              <select
                value={selectedClass}
                onChange={(e) => {
                  setUploadedImg(null);
                  setSelectedClass(Number(e.target.value));
                }}
                className="w-full px-2.5 py-1.5 bg-white border border-slate-200 rounded text-xs"
              >
                {GTSRB_CLASSES.map((c) => (
                  <option key={c.id} value={c.id}>
                    {c.name}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className="block font-medium text-slate-700 mb-1">Auto Occluder</label>
              <select
                value={autoOccluder}
                onChange={(e) => setAutoOccluder(e.target.value as OccluderType)}
                className="w-full px-2.5 py-1.5 bg-white border border-slate-200 rounded text-xs"
              >
                <option value="none">None</option>
                <option value="leaves">Leaves</option>
                <option value="mud">Mud</option>
                <option value="graffiti">Graffiti</option>
                <option value="mixed">Mixed</option>
              </select>
            </div>
          </div>

          {autoOccluder !== 'none' && (
            <div>
              <div className="flex justify-between text-slate-700 mb-1">
                <span>Auto Occlusion Coverage</span>
                <span className="font-mono tabular-nums">{Math.round(autoCoverage * 100)}%</span>
              </div>
              <input
                type="range"
                min={0.1}
                max={0.8}
                step={0.05}
                value={autoCoverage}
                onChange={(e) => setAutoCoverage(Number(e.target.value))}
                className="w-full lab-slider"
              />
            </div>
          )}
        </div>
      </aside>

      {/* Right Dual-Head Inference Telemetry & Feature Maps */}
      <section className="lg:col-span-7 space-y-6">
        {!hasTrained && (
          <div className="bg-amber-50 border border-amber-200 rounded-lg p-4 flex flex-wrap items-center justify-between gap-3">
            <div className="text-xs text-amber-900">
              <strong>Untrained Weights Active:</strong> Train the CNN for a few seconds to get
              calibrated road sign predictions and occlusion detection.
            </div>
            <button
              type="button"
              onClick={onRequestTrain}
              className="px-3 py-1.5 text-xs font-semibold text-white bg-amber-600 hover:bg-amber-700 rounded"
            >
              Train Model Now
            </button>
          </div>
        )}

        {/* Autonomous Driving Safety Decision Banner */}
        <div
          className={`bg-white border rounded-lg p-5 ${
            isOccludedPred ? 'border-amber-300' : 'border-emerald-300'
          }`}
        >
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="flex items-start gap-3">
              {isOccludedPred ? (
                <ShieldAlert className="w-5 h-5 text-amber-600 shrink-0 mt-0.5" />
              ) : (
                <CheckCircle2 className="w-5 h-5 text-emerald-600 shrink-0 mt-0.5" />
              )}
              <div>
                <div className="text-xs font-mono text-slate-500">
                  AUTONOMOUS VEHICLE PERCEPTION POLICY (τ = {decisionThreshold.toFixed(2)})
                </div>
                <div className="mt-1 text-base font-semibold text-slate-900">
                  {isOccludedPred
                    ? '▲ Occlusion Detected — Flag Uncertainty & Decelerate / Alert Driver'
                    : '● Sign Unobstructed — Accept Classification Output'}
                </div>
              </div>
            </div>
            <div className="text-right font-mono tabular-nums">
              <div className="text-xs text-slate-500">Head B: P(occluded)</div>
              <div
                className={`text-2xl font-semibold ${
                  isOccludedPred ? 'text-amber-700' : 'text-emerald-700'
                }`}
              >
                {result ? `${(result.occlusionProb * 100).toFixed(1)}%` : '—'}
              </div>
            </div>
          </div>
        </div>

        {/* Head A: Top-3 Sign Classification Probabilities */}
        <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
          <div className="flex items-center justify-between border-b border-slate-100 pb-3">
            <h3 className="text-sm font-semibold text-slate-900">
              Head A: Traffic Sign Classification Output (Softmax)
            </h3>
            <span className="text-xs font-mono text-slate-500">12 GTSRB Classes</span>
          </div>

          <div className="space-y-3">
            {(result?.top3Classes ?? []).map((cls, idx) => (
              <div key={cls.classIndex} className="space-y-1">
                <div className="flex items-center justify-between text-xs">
                  <span className={idx === 0 ? 'font-semibold text-slate-900' : 'text-slate-600'}>
                    {cls.className}{' '}
                    <span className="font-mono text-slate-400">({cls.classCode})</span>
                  </span>
                  <span className="font-mono tabular-nums font-semibold text-slate-900">
                    {(cls.prob * 100).toFixed(1)}%
                  </span>
                </div>
                <div className="w-full h-2 bg-slate-100 rounded overflow-hidden">
                  <div
                    className={`h-full transition-all duration-150 ${
                      idx === 0 ? 'bg-sky-600' : 'bg-slate-400'
                    }`}
                    style={{ width: `${Math.max(2, cls.prob * 100)}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Conv1 Feature Map Activations */}
        <div className="bg-white border border-slate-200 rounded-lg p-5">
          <div className="flex items-center justify-between border-b border-slate-100 pb-3">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                Conv2D Layer 1 Activation Feature Maps
              </h3>
              <p className="text-xs text-slate-500 mt-0.5">
                First 6 spatial edge/color filters extracted from the 32×32 RGB input tensor.
              </p>
            </div>
            <span className="text-xs font-mono text-slate-500">32 × 32 px</span>
          </div>

          <div className="mt-4 grid grid-cols-3 sm:grid-cols-6 gap-3">
            {(result?.featureMaps ?? []).map((url, idx) => (
              <div key={idx} className="space-y-1">
                <img
                  src={url}
                  alt={`Conv1 filter ${idx + 1} activation`}
                  referrerPolicy="no-referrer"
                  className="w-full aspect-square rounded border border-slate-200 object-cover"
                  style={{ imageRendering: 'pixelated' }}
                />
                <div className="text-[10px] font-mono text-center text-slate-500">
                  Filter #{idx + 1}
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>
    </div>
  );
};
