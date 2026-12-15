import React, { useState } from 'react';
import type { EpochMetrics, PRPoint } from '../types/perception';

interface LossCurveChartProps {
  history: EpochMetrics[];
  mode: 'loss' | 'metrics';
}

export const LossCurveChart: React.FC<LossCurveChartProps> = ({ history, mode }) => {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const width = 560;
  const height = 220;
  const pad = { top: 18, right: 20, bottom: 32, left: 46 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  if (history.length === 0) {
    return (
      <div className="h-[220px] flex items-center justify-center border border-dashed border-slate-200 rounded bg-slate-50/50 text-xs text-slate-500">
        Start training to record per-epoch loss, classification accuracy, precision, and recall telemetry.
      </div>
    );
  }

  const maxX = Math.max(1, history.length - 1);
  const toX = (idx: number) => pad.left + (history.length === 1 ? plotW / 2 : (idx / maxX) * plotW);

  let maxY = 1;
  if (mode === 'loss') {
    const maxLoss = Math.max(
      ...history.flatMap((h) => [h.totalLoss, h.valTotalLoss, h.clsLoss, h.occLoss]),
      0.5
    );
    maxY = Math.ceil(maxLoss * 10) / 10;
  }

  const toY = (val: number) => {
    const clamped = Math.max(0, Math.min(maxY, val));
    return pad.top + plotH - (clamped / maxY) * plotH;
  };

  const buildPath = (accessor: (h: EpochMetrics) => number) =>
    history
      .map((h, idx) => `${idx === 0 ? 'M' : 'L'} ${toX(idx).toFixed(1)} ${toY(accessor(h)).toFixed(1)}`)
      .join(' ');

  const activePoint = hoverIdx !== null && history[hoverIdx] ? history[hoverIdx] : history[history.length - 1];
  const activeIdx = hoverIdx !== null && history[hoverIdx] ? hoverIdx : history.length - 1;

  return (
    <div className="relative">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full h-auto select-none cursor-crosshair"
        onMouseLeave={() => setHoverIdx(null)}
        onMouseMove={(e) => {
          const rect = e.currentTarget.getBoundingClientRect();
          const relX = ((e.clientX - rect.left) / rect.width) * width - pad.left;
          const ratio = Math.max(0, Math.min(1, relX / plotW));
          const idx = Math.round(ratio * (history.length - 1));
          setHoverIdx(idx);
        }}
      >
        {/* Horizontal grid lines */}
        {[0, 0.25, 0.5, 0.75, 1].map((t) => {
          const yVal = t * maxY;
          const y = toY(yVal);
          return (
            <g key={t}>
              <line x1={pad.left} y1={y} x2={width - pad.right} y2={y} stroke="#e2e8f0" strokeWidth="1" />
              <text
                x={pad.left - 8}
                y={y + 3}
                textAnchor="end"
                className="fill-slate-400 text-[10px] font-mono tabular-nums"
              >
                {mode === 'loss' ? yVal.toFixed(2) : `${Math.round(yVal * 100)}%`}
              </text>
            </g>
          );
        })}

        {/* X Axis Epoch labels */}
        {history.map((h, idx) => {
          const step = history.length > 10 ? Math.ceil(history.length / 8) : 1;
          if (idx % step !== 0 && idx !== history.length - 1) return null;
          return (
            <text
              key={h.epoch}
              x={toX(idx)}
              y={height - 10}
              textAnchor="middle"
              className="fill-slate-400 text-[10px] font-mono tabular-nums"
            >
              E{h.epoch}
            </text>
          );
        })}

        {/* Crosshair vertical line */}
        {history.length > 0 && (
          <line
            x1={toX(activeIdx)}
            y1={pad.top}
            x2={toX(activeIdx)}
            y2={pad.top + plotH}
            stroke="#94a3b8"
            strokeDasharray="3 3"
            strokeWidth="1"
          />
        )}

        {mode === 'loss' ? (
          <>
            <path d={buildPath((h) => h.totalLoss)} fill="none" stroke="#0f172a" strokeWidth="2" />
            <path
              d={buildPath((h) => h.valTotalLoss)}
              fill="none"
              stroke="#0284c7"
              strokeWidth="2"
              strokeDasharray="4 3"
            />
            <path d={buildPath((h) => h.clsLoss)} fill="none" stroke="#64748b" strokeWidth="1.5" />
            <path d={buildPath((h) => h.occLoss)} fill="none" stroke="#d97706" strokeWidth="1.5" />
          </>
        ) : (
          <>
            <path d={buildPath((h) => h.valClsAcc)} fill="none" stroke="#0284c7" strokeWidth="2" />
            <path d={buildPath((h) => h.valOccPrecision)} fill="none" stroke="#059669" strokeWidth="2" />
            <path d={buildPath((h) => h.valOccRecall)} fill="none" stroke="#d97706" strokeWidth="2" />
            <path
              d={buildPath((h) => h.valOccF1)}
              fill="none"
              stroke="#0f172a"
              strokeWidth="1.75"
              strokeDasharray="4 3"
            />
          </>
        )}
      </svg>

      {/* Compact single-line HUD readout for hovered/latest epoch */}
      <div className="mt-2 pt-2 border-t border-slate-100 flex flex-wrap items-center justify-between gap-3 text-xs font-mono tabular-nums text-slate-600">
        <span className="font-semibold text-slate-900">Epoch {activePoint.epoch}</span>
        {mode === 'loss' ? (
          <div className="flex flex-wrap items-center gap-4">
            <span className="text-slate-900">Train Loss: {activePoint.totalLoss.toFixed(3)}</span>
            <span className="text-sky-700">Val Loss: {activePoint.valTotalLoss.toFixed(3)}</span>
            <span className="text-slate-500">Cls: {activePoint.clsLoss.toFixed(3)}</span>
            <span className="text-amber-700">Occ BCE: {activePoint.occLoss.toFixed(3)}</span>
          </div>
        ) : (
          <div className="flex flex-wrap items-center gap-4">
            <span className="text-sky-700">Val Sign Acc: {(activePoint.valClsAcc * 100).toFixed(1)}%</span>
            <span className="text-emerald-700">Occ Prec: {(activePoint.valOccPrecision * 100).toFixed(1)}%</span>
            <span className="text-amber-700">Occ Rec: {(activePoint.valOccRecall * 100).toFixed(1)}%</span>
            <span className="text-slate-900">Occ F1: {(activePoint.valOccF1 * 100).toFixed(1)}%</span>
          </div>
        )}
      </div>
    </div>
  );
};

interface PRCurveChartProps {
  prCurve: PRPoint[];
  activeThreshold: number;
  prAuc: number;
  onSelectThreshold: (t: number) => void;
}

export const PRCurveChart: React.FC<PRCurveChartProps> = ({
  prCurve,
  activeThreshold,
  prAuc,
  onSelectThreshold,
}) => {
  const width = 420;
  const height = 220;
  const pad = { top: 18, right: 18, bottom: 34, left: 44 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  if (prCurve.length === 0) {
    return (
      <div className="h-[220px] flex items-center justify-center border border-dashed border-slate-200 rounded bg-slate-50/50 text-xs text-slate-500">
        Precision-Recall curve populates after validation evaluation.
      </div>
    );
  }

  const sorted = [...prCurve].sort((a, b) => a.recall - b.recall);
  const toX = (r: number) => pad.left + r * plotW;
  const toY = (p: number) => pad.top + plotH - p * plotH;

  const linePath = sorted
    .map((pt, idx) => `${idx === 0 ? 'M' : 'L'} ${toX(pt.recall).toFixed(1)} ${toY(pt.precision).toFixed(1)}`)
    .join(' ');

  const areaPath = `${linePath} L ${toX(sorted[sorted.length - 1].recall).toFixed(1)} ${(
    pad.top + plotH
  ).toFixed(1)} L ${toX(sorted[0].recall).toFixed(1)} ${(pad.top + plotH).toFixed(1)} Z`;

  // Nearest point to active threshold
  const activePt = prCurve.reduce((best, cur) =>
    Math.abs(cur.threshold - activeThreshold) < Math.abs(best.threshold - activeThreshold) ? cur : best
  );

  return (
    <div>
      <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-auto select-none">
        {[0, 0.25, 0.5, 0.75, 1].map((v) => (
          <g key={v}>
            <line
              x1={pad.left}
              y1={toY(v)}
              x2={width - pad.right}
              y2={toY(v)}
              stroke="#e2e8f0"
              strokeWidth="1"
            />
            <text
              x={pad.left - 6}
              y={toY(v) + 3}
              textAnchor="end"
              className="fill-slate-400 text-[10px] font-mono tabular-nums"
            >
              {(v * 100).toFixed(0)}%
            </text>
            <line
              x1={toX(v)}
              y1={pad.top}
              x2={toX(v)}
              y2={pad.top + plotH}
              stroke="#f1f5f9"
              strokeWidth="1"
            />
            <text
              x={toX(v)}
              y={height - 12}
              textAnchor="middle"
              className="fill-slate-400 text-[10px] font-mono tabular-nums"
            >
              {(v * 100).toFixed(0)}%
            </text>
          </g>
        ))}

        <path d={areaPath} fill="rgba(2, 132, 199, 0.1)" />
        <path d={linePath} fill="none" stroke="#0284c7" strokeWidth="2" />

        {/* Clickable threshold operating points */}
        {prCurve.map((pt) => {
          const isCurrent = pt.threshold === activePt.threshold;
          return (
            <circle
              key={pt.threshold}
              cx={toX(pt.recall)}
              cy={toY(pt.precision)}
              r={isCurrent ? 5.5 : 3}
              fill={isCurrent ? '#d97706' : '#0284c7'}
              stroke="#ffffff"
              strokeWidth={isCurrent ? 1.5 : 1}
              className="cursor-pointer"
              onClick={() => onSelectThreshold(pt.threshold)}
            >
              <title>
                Threshold τ={pt.threshold.toFixed(2)} | Precision={(pt.precision * 100).toFixed(1)}% | Recall=
                {(pt.recall * 100).toFixed(1)}%
              </title>
            </circle>
          );
        })}

        <text x={pad.left + plotW / 2} y={height - 1} textAnchor="middle" className="fill-slate-500 text-[10px]">
          Occlusion Recall (Sensitivity)
        </text>
      </svg>

      <div className="mt-2 pt-2 border-t border-slate-100 flex items-center justify-between text-xs font-mono tabular-nums text-slate-600">
        <span>PR-AUC: <strong className="text-slate-900">{prAuc.toFixed(3)}</strong></span>
        <span>
          τ={activeThreshold.toFixed(2)} · P={(activePt.precision * 100).toFixed(1)}% · R=
          {(activePt.recall * 100).toFixed(1)}%
        </span>
      </div>
    </div>
  );
};
