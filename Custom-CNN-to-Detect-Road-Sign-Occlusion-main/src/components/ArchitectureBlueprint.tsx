import React, { useMemo } from 'react';
import type { ModelConfig } from '../types/perception';
import { describeModelArchitecture } from '../engine/cnnModel';

interface ArchitectureBlueprintProps {
  config: ModelConfig;
  isTraining: boolean;
  onUpdateConfig: (patch: Partial<ModelConfig>) => void;
  onRebuildAndTrain: () => void;
}

export const ArchitectureBlueprint: React.FC<ArchitectureBlueprintProps> = ({
  config,
  isTraining,
  onUpdateConfig,
  onRebuildAndTrain,
}) => {
  const { layers, totalParams } = useMemo(() => describeModelArchitecture(config), [config]);

  const convFilters = Array.from(
    { length: config.numConvBlocks },
    (_, i) => config.baseFilters * Math.pow(2, i)
  );

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
      {/* Left Column: Hyperparameter & Loss Weight Controls */}
      <aside className="lg:col-span-4 bg-white border border-slate-200 rounded-lg p-5 space-y-5">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            02. Dual-Head CNN Configuration
          </h2>
          <p className="mt-1.5 text-sm text-slate-600 leading-relaxed">
            Configure the shared convolutional feature extractor and balance the multi-task loss
            between traffic sign classification and binary occlusion detection.
          </p>
        </div>

        <div className="pt-4 border-t border-slate-100 space-y-4">
          <div>
            <label className="block text-xs font-medium text-slate-700 mb-1.5">
              Convolutional Backbone Depth
            </label>
            <div className="grid grid-cols-3 gap-1 p-1 bg-slate-100 rounded-md">
              {([2, 3, 4] as const).map((n) => (
                <button
                  key={n}
                  type="button"
                  disabled={isTraining}
                  onClick={() => onUpdateConfig({ numConvBlocks: n })}
                  className={`py-1.5 text-xs font-medium rounded transition-colors ${
                    config.numConvBlocks === n
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  } disabled:opacity-50`}
                >
                  {n} Blocks
                </button>
              ))}
            </div>
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-700 mb-1.5">
              Base Conv2D Filters
            </label>
            <div className="grid grid-cols-3 gap-1 p-1 bg-slate-100 rounded-md">
              {([16, 24, 32] as const).map((f) => (
                <button
                  key={f}
                  type="button"
                  disabled={isTraining}
                  onClick={() => onUpdateConfig({ baseFilters: f })}
                  className={`py-1.5 text-xs font-mono font-medium rounded transition-colors ${
                    config.baseFilters === f
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  } disabled:opacity-50`}
                >
                  {f} ch
                </button>
              ))}
            </div>
          </div>

          <div>
            <div className="flex justify-between text-xs font-medium text-slate-700 mb-1.5">
              <span>Shared Dropout Rate</span>
              <span className="font-mono tabular-nums">{config.dropoutRate.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0}
              max={0.5}
              step={0.05}
              disabled={isTraining}
              value={config.dropoutRate}
              onChange={(e) => onUpdateConfig({ dropoutRate: Number(e.target.value) })}
              className="w-full lab-slider"
            />
          </div>

          <div className="pt-3 border-t border-slate-100 space-y-3">
            <div className="text-xs font-semibold text-slate-900">Multi-Task Loss Weights</div>
            <div>
              <div className="flex justify-between text-xs text-slate-700 mb-1">
                <span>Sign Class Weight (α)</span>
                <span className="font-mono tabular-nums">{config.clsLossWeight.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.2}
                max={2.0}
                step={0.1}
                disabled={isTraining}
                value={config.clsLossWeight}
                onChange={(e) => onUpdateConfig({ clsLossWeight: Number(e.target.value) })}
                className="w-full lab-slider"
              />
            </div>

            <div>
              <div className="flex justify-between text-xs text-slate-700 mb-1">
                <span>Occlusion BCE Weight (β)</span>
                <span className="font-mono tabular-nums">{config.occLossWeight.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.2}
                max={3.0}
                step={0.1}
                disabled={isTraining}
                value={config.occLossWeight}
                onChange={(e) => onUpdateConfig({ occLossWeight: Number(e.target.value) })}
                className="w-full lab-slider"
              />
            </div>
          </div>

          <div className="pt-3 border-t border-slate-100 grid grid-cols-2 gap-3">
            <div>
              <label className="block text-xs text-slate-600 mb-1">Learning Rate</label>
              <select
                disabled={isTraining}
                value={config.learningRate}
                onChange={(e) => onUpdateConfig({ learningRate: Number(e.target.value) })}
                className="w-full px-2 py-1.5 text-xs font-mono bg-white border border-slate-200 rounded"
              >
                <option value={0.003}>3e-3</option>
                <option value={0.0015}>1.5e-3</option>
                <option value={0.001}>1e-3</option>
                <option value={0.0005}>5e-4</option>
              </select>
            </div>
            <div>
              <label className="block text-xs text-slate-600 mb-1">Epochs</label>
              <select
                disabled={isTraining}
                value={config.epochs}
                onChange={(e) => onUpdateConfig({ epochs: Number(e.target.value) })}
                className="w-full px-2 py-1.5 text-xs font-mono bg-white border border-slate-200 rounded"
              >
                <option value={10}>10</option>
                <option value={15}>15</option>
                <option value={20}>20</option>
                <option value={30}>30</option>
              </select>
            </div>
          </div>

          <button
            type="button"
            disabled={isTraining}
            onClick={onRebuildAndTrain}
            className="w-full px-4 py-2 text-xs font-semibold text-white bg-sky-600 hover:bg-sky-700 disabled:opacity-50 rounded-md transition-colors"
          >
            Compile & Train This Architecture
          </button>
        </div>
      </aside>

      {/* Right Viewport: Dual-Head Topology Diagram & Layer Table */}
      <section className="lg:col-span-8 space-y-6">
        <div className="bg-white border border-slate-200 rounded-lg p-5">
          <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-slate-100">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                Multi-Task Network Topology
              </h3>
              <p className="text-xs text-slate-500 mt-0.5 font-mono tabular-nums">
                Total Trainable Parameters: {totalParams.toLocaleString()} · Input: 32×32×3 RGB
              </p>
            </div>
            <div className="text-xs font-mono text-slate-700 bg-slate-50 border border-slate-200 rounded px-3 py-1.5">
              L_total = {config.clsLossWeight.toFixed(1)}·L_CE(class) + {config.occLossWeight.toFixed(1)}
              ·L_BCE(occluded)
            </div>
          </div>

          {/* Crisp SVG Functional Graph */}
          <div className="mt-4 overflow-x-auto">
            <svg viewBox="0 0 820 260" className="w-full min-w-[660px] h-auto">
              <defs>
                <marker
                  id="arrow"
                  viewBox="0 0 10 10"
                  refX="8"
                  refY="5"
                  markerWidth="6"
                  markerHeight="6"
                  orient="auto-start-reverse"
                >
                  <path d="M 0 1 L 10 5 L 0 9 z" fill="#64748b" />
                </marker>
              </defs>

              {/* Input node */}
              <rect x="14" y="95" width="94" height="70" rx="6" fill="#f8fafc" stroke="#cbd5e1" />
              <text x="61" y="124" textAnchor="middle" className="fill-slate-900 text-[11px] font-semibold">
                Input RGB
              </text>
              <text x="61" y="142" textAnchor="middle" className="fill-slate-500 text-[10px] font-mono">
                32×32×3
              </text>

              {/* Backbone Blocks */}
              {convFilters.map((f, idx) => {
                const x = 132 + idx * 82;
                const spatial = Math.max(2, Math.floor(32 / Math.pow(2, idx + 1)));
                return (
                  <g key={idx}>
                    <line
                      x1={x - 24}
                      y1="130"
                      x2={x - 4}
                      y2="130"
                      stroke="#64748b"
                      strokeWidth="1.5"
                      markerEnd="url(#arrow)"
                    />
                    <rect
                      x={x}
                      y="86"
                      width="62"
                      height="88"
                      rx="6"
                      fill="#f1f5f9"
                      stroke="#94a3b8"
                    />
                    <text
                      x={x + 31}
                      y="112"
                      textAnchor="middle"
                      className="fill-slate-900 text-[10px] font-semibold"
                    >
                      Conv {idx + 1}
                    </text>
                    <text
                      x={x + 31}
                      y="128"
                      textAnchor="middle"
                      className="fill-slate-600 text-[9px] font-mono"
                    >
                      {f}×3×3
                    </text>
                    <text
                      x={x + 31}
                      y="143"
                      textAnchor="middle"
                      className="fill-slate-500 text-[9px] font-mono"
                    >
                      BN+Pool
                    </text>
                    <text
                      x={x + 31}
                      y="158"
                      textAnchor="middle"
                      className="fill-sky-700 text-[9px] font-mono"
                    >
                      {spatial}×{spatial}
                    </text>
                  </g>
                );
              })}

              {/* Shared Latent Dense */}
              {(() => {
                const latentX = 132 + convFilters.length * 82 + 4;
                const prevEnd = latentX - 24;
                return (
                  <g>
                    <line
                      x1={prevEnd}
                      y1="130"
                      x2={latentX - 4}
                      y2="130"
                      stroke="#64748b"
                      strokeWidth="1.5"
                      markerEnd="url(#arrow)"
                    />
                    <rect
                      x={latentX}
                      y="90"
                      width="102"
                      height="80"
                      rx="6"
                      fill="#f8fafc"
                      stroke="#0f172a"
                      strokeWidth="1.5"
                    />
                    <text
                      x={latentX + 51}
                      y="118"
                      textAnchor="middle"
                      className="fill-slate-900 text-[11px] font-semibold"
                    >
                      Shared Latent
                    </text>
                    <text
                      x={latentX + 51}
                      y="135"
                      textAnchor="middle"
                      className="fill-slate-600 text-[10px] font-mono"
                    >
                      Dense(128)
                    </text>
                    <text
                      x={latentX + 51}
                      y="151"
                      textAnchor="middle"
                      className="fill-slate-500 text-[9px] font-mono"
                    >
                      Drop({config.dropoutRate.toFixed(2)})
                    </text>

                    {/* Split arrows to Dual Heads */}
                    <path
                      d={`M ${latentX + 102} 115 C ${latentX + 132} 115, ${latentX + 132} 58, ${
                        latentX + 162
                      } 58`}
                      fill="none"
                      stroke="#0284c7"
                      strokeWidth="1.75"
                      markerEnd="url(#arrow)"
                    />
                    <path
                      d={`M ${latentX + 102} 145 C ${latentX + 132} 145, ${latentX + 132} 198, ${
                        latentX + 162
                      } 198`}
                      fill="none"
                      stroke="#d97706"
                      strokeWidth="1.75"
                      markerEnd="url(#arrow)"
                    />

                    {/* Head A: Sign Class Softmax */}
                    <rect
                      x={latentX + 166}
                      y="22"
                      width="162"
                      height="74"
                      rx="6"
                      fill="#f0f9ff"
                      stroke="#0284c7"
                      strokeWidth="1.5"
                    />
                    <text
                      x={latentX + 247}
                      y="46"
                      textAnchor="middle"
                      className="fill-sky-900 text-[11px] font-semibold"
                    >
                      Head A: Sign Classification
                    </text>
                    <text
                      x={latentX + 247}
                      y="64"
                      textAnchor="middle"
                      className="fill-sky-700 text-[10px] font-mono"
                    >
                      Dense(12, Softmax)
                    </text>
                    <text
                      x={latentX + 247}
                      y="80"
                      textAnchor="middle"
                      className="fill-slate-600 text-[9px] font-mono"
                    >
                      Categorical Cross-Entropy
                    </text>

                    {/* Head B: Occlusion Binary Sigmoid */}
                    <rect
                      x={latentX + 166}
                      y="162"
                      width="162"
                      height="74"
                      rx="6"
                      fill="#fffbeb"
                      stroke="#d97706"
                      strokeWidth="1.5"
                    />
                    <text
                      x={latentX + 247}
                      y="186"
                      textAnchor="middle"
                      className="fill-amber-900 text-[11px] font-semibold"
                    >
                      Head B: Occlusion Detector
                    </text>
                    <text
                      x={latentX + 247}
                      y="204"
                      textAnchor="middle"
                      className="fill-amber-800 text-[10px] font-mono"
                    >
                      Dense(32) → Dense(1, Sigmoid)
                    </text>
                    <text
                      x={latentX + 247}
                      y="220"
                      textAnchor="middle"
                      className="fill-slate-600 text-[9px] font-mono"
                    >
                      Binary Cross-Entropy
                    </text>
                  </g>
                );
              })()}
            </svg>
          </div>
        </div>

        {/* Layer-by-layer specification table */}
        <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
          <div className="px-5 py-3.5 border-b border-slate-100 flex items-center justify-between">
            <h3 className="text-sm font-semibold text-slate-900">Layer Tensor Specification</h3>
            <span className="text-xs font-mono tabular-nums text-slate-500">
              {layers.length} layers · {totalParams.toLocaleString()} params
            </span>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="bg-slate-50 border-b border-slate-200 text-slate-500">
                  <th className="py-2.5 px-4 font-medium">Layer Name</th>
                  <th className="py-2.5 px-4 font-medium">Operation</th>
                  <th className="py-2.5 px-4 font-medium">Output Shape</th>
                  <th className="py-2.5 px-4 font-medium text-right">Parameters</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                {layers.map((layer) => (
                  <tr key={layer.name} className="hover:bg-slate-50/70">
                    <td className="py-2 px-4 text-slate-900 font-medium">{layer.name}</td>
                    <td className="py-2 px-4 font-sans text-slate-700">
                      <span
                        className={
                          layer.branch === 'classification'
                            ? 'text-sky-700 font-medium'
                            : layer.branch === 'occlusion'
                            ? 'text-amber-700 font-medium'
                            : ''
                        }
                      >
                        {layer.type}
                      </span>
                    </td>
                    <td className="py-2 px-4 text-slate-600">{layer.outputShape}</td>
                    <td className="py-2 px-4 text-right text-slate-900">
                      {layer.params.toLocaleString()}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>
    </div>
  );
};
