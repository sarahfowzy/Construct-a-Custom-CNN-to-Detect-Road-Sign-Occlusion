import React, { useMemo, useState } from 'react';
import { RefreshCw, Layers, Eye } from 'lucide-react';
import type { GeneratedSample, ModelConfig, OccluderType } from '../types/perception';
import { GTSRB_CLASSES, renderTrafficSignSample } from '../engine/signRenderer';

interface DatasetOcclusionStudioProps {
  trainSamples: GeneratedSample[];
  valSamples: GeneratedSample[];
  config: ModelConfig;
  datasetSeed: number;
  onUpdateConfig: (patch: Partial<ModelConfig>) => void;
  onRegenerateDataset: () => void;
}

const OCCLUDER_FILTERS: { id: 'all' | OccluderType; label: string }[] = [
  { id: 'all', label: 'All Samples' },
  { id: 'none', label: 'Unoccluded' },
  { id: 'leaves', label: 'Leaves' },
  { id: 'mud', label: 'Mud' },
  { id: 'graffiti', label: 'Graffiti' },
  { id: 'mixed', label: 'Mixed' },
];

export const DatasetOcclusionStudio: React.FC<DatasetOcclusionStudioProps> = ({
  trainSamples,
  valSamples,
  config,
  datasetSeed,
  onUpdateConfig,
  onRegenerateDataset,
}) => {
  const [splitView, setSplitView] = useState<'train' | 'val'>('train');
  const [occluderFilter, setOccluderFilter] = useState<'all' | OccluderType>('all');
  const [classFilter, setClassFilter] = useState<number | 'all'>('all');
  const [showMaskOverlay, setShowMaskOverlay] = useState(false);
  const [selectedId, setSelectedId] = useState<string | null>(null);

  // Interactive augmentation sandbox preview
  const [sandboxClass, setSandboxClass] = useState<number>(4); // STOP sign default
  const [sandboxOccluder, setSandboxOccluder] = useState<OccluderType>('leaves');
  const [sandboxCoverage, setSandboxCoverage] = useState<number>(0.42);
  const [sandboxSeed, setSandboxSeed] = useState<number>(404);

  const activePool = splitView === 'train' ? trainSamples : valSamples;

  const filteredSamples = useMemo(() => {
    return activePool.filter((s) => {
      if (occluderFilter !== 'all' && s.occluderType !== occluderFilter) return false;
      if (classFilter !== 'all' && s.classIndex !== classFilter) return false;
      return true;
    });
  }, [activePool, occluderFilter, classFilter]);

  const selectedSample = useMemo(() => {
    if (selectedId) {
      const found = activePool.find((s) => s.id === selectedId);
      if (found) return found;
    }
    return filteredSamples[0] ?? activePool[0] ?? null;
  }, [activePool, filteredSamples, selectedId]);

  const sandboxSample = useMemo(() => {
    return renderTrafficSignSample(
      {
        classIndex: sandboxClass,
        occluderType: sandboxOccluder,
        targetCoverage: sandboxCoverage,
        seed: sandboxSeed,
        size: 160,
        perspectiveJitter: 0.35,
        brightnessJitter: 0.2,
        noiseLevel: 0.15,
        occlusionThreshold: config.occlusionLabelThreshold,
      },
      'train',
      'sandbox'
    );
  }, [sandboxClass, sandboxOccluder, sandboxCoverage, sandboxSeed, config.occlusionLabelThreshold]);

  const splitStats = useMemo(() => {
    const occCount = activePool.filter((s) => s.isOccluded).length;
    const meanCov =
      activePool.length > 0
        ? activePool.reduce((acc, s) => acc + s.occlusionRatio, 0) / activePool.length
        : 0;
    return {
      total: activePool.length,
      occluded: occCount,
      clean: activePool.length - occCount,
      meanCov,
    };
  }, [activePool]);

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
      {/* Left Control & Parameter Column */}
      <aside className="lg:col-span-4 bg-white border border-slate-200 rounded-lg p-5 space-y-6">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            01. GTSRB Synthetic Occlusion Pipeline
          </h2>
          <p className="mt-1.5 text-sm text-slate-600 leading-relaxed">
            Generates 12 German traffic sign classes with geometric jitter, sensor noise, and
            procedural occluders. Ground-truth binary labels are derived directly from the
            pixel-exact sign foreground occlusion mask.
          </p>
        </div>

        {/* Dataset Split Sizes */}
        <div className="pt-4 border-t border-slate-100 space-y-4">
          <div>
            <div className="flex items-center justify-between text-xs font-medium text-slate-700 mb-1.5">
              <span>Training Set Size</span>
              <span className="font-mono tabular-nums text-slate-900">
                {config.trainSampleCount} samples
              </span>
            </div>
            <input
              type="range"
              min={120}
              max={480}
              step={48}
              value={config.trainSampleCount}
              onChange={(e) => onUpdateConfig({ trainSampleCount: Number(e.target.value) })}
              className="w-full lab-slider"
            />
          </div>

          <div>
            <div className="flex items-center justify-between text-xs font-medium text-slate-700 mb-1.5">
              <span>Validation Set Size</span>
              <span className="font-mono tabular-nums text-slate-900">
                {config.valSampleCount} samples
              </span>
            </div>
            <input
              type="range"
              min={48}
              max={240}
              step={24}
              value={config.valSampleCount}
              onChange={(e) => onUpdateConfig({ valSampleCount: Number(e.target.value) })}
              className="w-full lab-slider"
            />
          </div>

          <div>
            <div className="flex items-center justify-between text-xs font-medium text-slate-700 mb-1.5">
              <span>Positive Occlusion Label Cutoff</span>
              <span className="font-mono tabular-nums text-slate-900">
                {(config.occlusionLabelThreshold * 100).toFixed(0)}% area
              </span>
            </div>
            <input
              type="range"
              min={0.05}
              max={0.4}
              step={0.05}
              value={config.occlusionLabelThreshold}
              onChange={(e) =>
                onUpdateConfig({ occlusionLabelThreshold: Number(e.target.value) })
              }
              className="w-full lab-slider"
            />
            <p className="mt-1 text-xs text-slate-500">
              Signs with at least {(config.occlusionLabelThreshold * 100).toFixed(0)}% occluded
              surface area receive label <span className="font-mono">y_occ = 1</span>.
            </p>
          </div>

          <button
            type="button"
            onClick={onRegenerateDataset}
            className="w-full inline-flex items-center justify-center gap-2 px-4 py-2 text-xs font-semibold text-white bg-slate-900 hover:bg-slate-800 rounded-md transition-colors"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            Regenerate Dataset Batch (Seed #{datasetSeed})
          </button>
        </div>

        {/* Interactive Occluder Sandbox */}
        <div className="pt-4 border-t border-slate-100 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-slate-900">Occluder Sandbox</h3>
            <button
              type="button"
              onClick={() => setSandboxSeed((s) => s + 17)}
              className="text-xs font-medium text-sky-700 hover:text-sky-800"
            >
              Randomize Stamp
            </button>
          </div>

          <div className="grid grid-cols-2 gap-3 items-center">
            <div className="space-y-1.5">
              <img
                src={showMaskOverlay ? sandboxSample.maskOverlayDataUrl : sandboxSample.previewDataUrl}
                alt={`${sandboxSample.className} synthetic occlusion preview`}
                referrerPolicy="no-referrer"
                className="w-full aspect-square object-cover rounded border border-slate-200 bg-slate-100"
              />
              <div className="text-[11px] font-mono tabular-nums text-slate-600 flex items-center justify-between">
                <span>Cov: {(sandboxSample.occlusionRatio * 100).toFixed(1)}%</span>
                <span className={sandboxSample.isOccluded ? 'text-amber-700 font-semibold' : 'text-emerald-700 font-semibold'}>
                  {sandboxSample.isOccluded ? 'OCCLUDED (1)' : 'CLEAR (0)'}
                </span>
              </div>
            </div>

            <div className="space-y-2.5 text-xs">
              <div>
                <label className="block text-slate-600 mb-1">Traffic Sign</label>
                <select
                  value={sandboxClass}
                  onChange={(e) => setSandboxClass(Number(e.target.value))}
                  className="w-full px-2 py-1.5 text-xs bg-white border border-slate-200 rounded focus:outline-none focus:border-sky-600"
                >
                  {GTSRB_CLASSES.map((c) => (
                    <option key={c.id} value={c.id}>
                      {c.name}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="block text-slate-600 mb-1">Occluder</label>
                <select
                  value={sandboxOccluder}
                  onChange={(e) => setSandboxOccluder(e.target.value as OccluderType)}
                  className="w-full px-2 py-1.5 text-xs bg-white border border-slate-200 rounded focus:outline-none focus:border-sky-600"
                >
                  <option value="none">None (Clean)</option>
                  <option value="leaves">Leaves / Foliage</option>
                  <option value="mud">Mud Splatter</option>
                  <option value="graffiti">Spray Graffiti</option>
                  <option value="mixed">Mixed Occluders</option>
                </select>
              </div>

              <div>
                <div className="flex justify-between text-slate-600 mb-1">
                  <span>Intensity</span>
                  <span className="font-mono tabular-nums">{Math.round(sandboxCoverage * 100)}%</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={0.85}
                  step={0.05}
                  value={sandboxCoverage}
                  onChange={(e) => setSandboxCoverage(Number(e.target.value))}
                  className="w-full lab-slider"
                />
              </div>
            </div>
          </div>
        </div>
      </aside>

      {/* Main Viewport: Sample Inspector & Dataset Grid */}
      <section className="lg:col-span-8 space-y-6">
        {/* Selected Sample Diagnostic Strip */}
        {selectedSample && (
          <div className="bg-white border border-slate-200 rounded-lg p-5">
            <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-slate-100">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  Sample Inspection: {selectedSample.className}
                </h3>
                <p className="text-xs text-slate-500 mt-0.5 font-mono tabular-nums">
                  {selectedSample.classCode} · GTSRB Class #{selectedSample.classIndex} · Split:{' '}
                  {selectedSample.split.toUpperCase()}
                </p>
              </div>
              <button
                type="button"
                onClick={() => setShowMaskOverlay((v) => !v)}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded border transition-colors ${
                  showMaskOverlay
                    ? 'bg-sky-50 border-sky-200 text-sky-800'
                    : 'bg-white border-slate-200 text-slate-700 hover:bg-slate-50'
                }`}
              >
                <Layers className="w-3.5 h-3.5" />
                {showMaskOverlay ? 'Showing Occlusion Mask' : 'Overlay Foreground Mask'}
              </button>
            </div>

            <div className="mt-4 grid grid-cols-1 sm:grid-cols-3 gap-5 items-center">
              <div className="flex items-center gap-4">
                <img
                  src={selectedSample.previewDataUrl}
                  alt={selectedSample.className}
                  referrerPolicy="no-referrer"
                  className="w-24 h-24 rounded border border-slate-200 object-cover shrink-0"
                />
                <img
                  src={selectedSample.maskOverlayDataUrl}
                  alt={`${selectedSample.className} pixel occlusion mask`}
                  referrerPolicy="no-referrer"
                  className="w-24 h-24 rounded border border-slate-200 object-cover shrink-0"
                />
              </div>

              <div className="sm:col-span-2 grid grid-cols-2 sm:grid-cols-4 gap-4">
                <div>
                  <div className="text-xs text-slate-500">Occluder Type</div>
                  <div className="mt-1 text-sm font-semibold text-slate-900 capitalize">
                    {selectedSample.occluderType === 'none' ? 'Clean' : selectedSample.occluderType}
                  </div>
                </div>
                <div>
                  <div className="text-xs text-slate-500">Pixel Coverage</div>
                  <div className="mt-1 text-sm font-mono font-semibold tabular-nums text-slate-900">
                    {(selectedSample.occlusionRatio * 100).toFixed(1)}%
                  </div>
                </div>
                <div>
                  <div className="text-xs text-slate-500">Binary Label</div>
                  <div
                    className={`mt-1 text-sm font-mono font-semibold ${
                      selectedSample.isOccluded ? 'text-amber-700' : 'text-emerald-700'
                    }`}
                  >
                    {selectedSample.isOccluded ? '▲ Occluded (1)' : '● Clear (0)'}
                  </div>
                </div>
                <div>
                  <div className="text-xs text-slate-500">CNN Tensor</div>
                  <div className="mt-1 text-sm font-mono tabular-nums text-slate-900">
                    32 × 32 × 3
                  </div>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* Filter Toolbar & Generated Dataset Grid */}
        <div className="bg-white border border-slate-200 rounded-lg p-5">
          <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-slate-100">
            <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-md">
              <button
                type="button"
                onClick={() => setSplitView('train')}
                className={`px-3 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap ${
                  splitView === 'train'
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Train ({trainSamples.length})
              </button>
              <button
                type="button"
                onClick={() => setSplitView('val')}
                className={`px-3 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap ${
                  splitView === 'val'
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Validation ({valSamples.length})
              </button>
            </div>

            <div className="flex flex-wrap items-center gap-3 text-xs text-slate-600 font-mono tabular-nums">
              <span>Clean: {splitStats.clean}</span>
              <span aria-hidden="true">·</span>
              <span>Occluded: {splitStats.occluded}</span>
              <span aria-hidden="true">·</span>
              <span>Mean Cov: {(splitStats.meanCov * 100).toFixed(1)}%</span>
            </div>
          </div>

          {/* Occluder & Class Filters */}
          <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-1 p-1 bg-slate-100 rounded-md">
              {OCCLUDER_FILTERS.map((f) => (
                <button
                  key={f.id}
                  type="button"
                  onClick={() => setOccluderFilter(f.id)}
                  className={`px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap ${
                    occluderFilter === f.id
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {f.label}
                </button>
              ))}
            </div>

            <select
              value={classFilter}
              onChange={(e) =>
                setClassFilter(e.target.value === 'all' ? 'all' : Number(e.target.value))
              }
              aria-label="Filter by traffic sign class"
              className="px-2.5 py-1.5 text-xs bg-white border border-slate-200 rounded-md text-slate-700 focus:outline-none focus:border-sky-600"
            >
              <option value="all">All 12 GTSRB Classes</option>
              {GTSRB_CLASSES.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.name} ({c.code})
                </option>
              ))}
            </select>
          </div>

          {/* Thumbnail Grid */}
          <div className="mt-4 grid grid-cols-3 sm:grid-cols-4 md:grid-cols-6 gap-3 max-h-[440px] overflow-y-auto pr-1">
            {filteredSamples.slice(0, 48).map((sample) => {
              const isSelected = selectedSample?.id === sample.id;
              return (
                <button
                  key={sample.id}
                  type="button"
                  onClick={() => setSelectedId(sample.id)}
                  className={`text-left p-1.5 rounded border transition-colors focus-visible:outline-2 focus-visible:outline-sky-600 ${
                    isSelected
                      ? 'border-sky-600 bg-sky-50/40'
                      : 'border-slate-200 hover:border-slate-300 bg-white'
                  }`}
                >
                  <div className="relative">
                    <img
                      src={showMaskOverlay ? sample.maskOverlayDataUrl : sample.previewDataUrl}
                      alt={sample.className}
                      referrerPolicy="no-referrer"
                      className="w-full aspect-square object-cover rounded-sm"
                    />
                  </div>
                  <div className="mt-1.5 truncate text-[11px] font-medium text-slate-900">
                    {sample.className}
                  </div>
                  <div className="flex items-center justify-between text-[10px] font-mono tabular-nums text-slate-500">
                    <span>{sample.occluderType === 'none' ? 'clean' : sample.occluderType}</span>
                    <span className={sample.isOccluded ? 'text-amber-700 font-semibold' : ''}>
                      {(sample.occlusionRatio * 100).toFixed(0)}%
                    </span>
                  </div>
                </button>
              );
            })}
          </div>

          {filteredSamples.length > 48 && (
            <p className="mt-3 text-xs text-slate-500 flex items-center gap-1.5">
              <Eye className="w-3.5 h-3.5" />
              Showing first 48 of {filteredSamples.length} matching samples (all {activePool.length}{' '}
              tensors are used during training and validation).
            </p>
          )}
        </div>
      </section>
    </div>
  );
};
