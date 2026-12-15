import React, { useMemo, useState } from 'react';
import { Play, Square, RotateCcw, AlertTriangle, CheckCircle2, ShieldAlert } from 'lucide-react';
import type {
  EpochMetrics,
  EvaluationMetrics,
  ModelConfig,
  SamplePrediction,
} from '../types/perception';
import { LossCurveChart, PRCurveChart } from './ScientificCharts';

interface TrainingEvalConsoleProps {
  config: ModelConfig;
  isTraining: boolean;
  history: EpochMetrics[];
  valPredictions: SamplePrediction[];
  evalMetrics: EvaluationMetrics | null;
  decisionThreshold: number;
  onChangeThreshold: (t: number) => void;
  onStartTraining: () => void;
  onStopTraining: () => void;
  onResetModel: () => void;
  onOpenInferenceWithSample: (sampleId: string) => void;
}

type AuditFilter = 'all' | 'fn' | 'fp' | 'tp' | 'cls_err';

export const TrainingEvalConsole: React.FC<TrainingEvalConsoleProps> = ({
  config,
  isTraining,
  history,
  valPredictions,
  evalMetrics,
  decisionThreshold,
  onChangeThreshold,
  onStartTraining,
  onStopTraining,
  onResetModel,
  onOpenInferenceWithSample,
}) => {
  const [chartTab, setChartTab] = useState<'loss' | 'metrics'>('metrics');
  const [auditFilter, setAuditFilter] = useState<AuditFilter>('all');

  const latestEpoch = history.length > 0 ? history[history.length - 1] : null;

  const filteredAuditSamples = useMemo(() => {
    return valPredictions.filter((p) => {
      const predOcc = p.predictedOcclusionProb >= decisionThreshold;
      if (auditFilter === 'fn') return !predOcc && p.actualOccluded;
      if (auditFilter === 'fp') return predOcc && !p.actualOccluded;
      if (auditFilter === 'tp') return predOcc && p.actualOccluded;
      if (auditFilter === 'cls_err') return p.predictedClassIndex !== p.classIndex;
      return true;
    });
  }, [valPredictions, auditFilter, decisionThreshold]);

  return (
    <div className="space-y-6">
      {/* Top KPI Strip (4-column full-width below workspace bar) */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-white border border-slate-200 rounded-lg p-4">
          <div className="text-xs font-medium text-slate-500">Occlusion Precision</div>
          <div className="mt-1.5 flex items-baseline gap-2">
            <span className="text-2xl font-mono font-semibold tabular-nums text-slate-900">
              {evalMetrics ? `${(evalMetrics.precision * 100).toFixed(1)}` : '—'}
            </span>
            <span className="text-xs font-mono text-slate-400">%</span>
          </div>
          <div className="mt-1 text-xs font-mono tabular-nums text-slate-500">
            TP / (TP + FP) at τ={decisionThreshold.toFixed(2)}
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg p-4">
          <div className="text-xs font-medium text-slate-500">Occlusion Recall (Safety)</div>
          <div className="mt-1.5 flex items-baseline gap-2">
            <span className="text-2xl font-mono font-semibold tabular-nums text-slate-900">
              {evalMetrics ? `${(evalMetrics.recall * 100).toFixed(1)}` : '—'}
            </span>
            <span className="text-xs font-mono text-slate-400">%</span>
          </div>
          <div className="mt-1 text-xs font-mono tabular-nums text-slate-500">
            {evalMetrics ? `${evalMetrics.fn} missed occlusions (FN)` : 'Awaiting evaluation'}
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg p-4">
          <div className="text-xs font-medium text-slate-500">Occlusion F1 / PR-AUC</div>
          <div className="mt-1.5 flex items-baseline gap-2">
            <span className="text-2xl font-mono font-semibold tabular-nums text-slate-900">
              {evalMetrics ? `${(evalMetrics.f1 * 100).toFixed(1)}` : '—'}
            </span>
            <span className="text-xs font-mono text-slate-400">% F1</span>
          </div>
          <div className="mt-1 text-xs font-mono tabular-nums text-sky-700">
            {evalMetrics ? `PR-AUC: ${evalMetrics.prAuc.toFixed(3)}` : 'Awaiting evaluation'}
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg p-4">
          <div className="text-xs font-medium text-slate-500">Sign Classification Accuracy</div>
          <div className="mt-1.5 flex items-baseline gap-2">
            <span className="text-2xl font-mono font-semibold tabular-nums text-slate-900">
              {evalMetrics ? `${(evalMetrics.overallClsAcc * 100).toFixed(1)}` : '—'}
            </span>
            <span className="text-xs font-mono text-slate-400">%</span>
          </div>
          <div className="mt-1 text-xs font-mono tabular-nums text-slate-500">
            {evalMetrics
              ? `Clean: ${(evalMetrics.cleanClsAcc * 100).toFixed(0)}% · Occ: ${(
                  evalMetrics.occludedClsAcc * 100
                ).toFixed(0)}%`
              : '12 GTSRB Classes'}
          </div>
        </div>
      </div>

      {/* Main Split Console: Left Control Column + Right Telemetry Viewport */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left Control & Safety Calibration Column */}
        <aside className="lg:col-span-4 bg-white border border-slate-200 rounded-lg p-5 space-y-5">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              03. Training & Safety Calibration
            </h2>
            <p className="mt-1.5 text-sm text-slate-600 leading-relaxed">
              Trains the dual-head CNN directly in-browser via TensorFlow.js, then calibrates the
              occlusion probability threshold τ to balance safety recall against false alerts.
            </p>
          </div>

          <div className="flex items-center gap-2">
            {isTraining ? (
              <button
                type="button"
                onClick={onStopTraining}
                className="flex-1 inline-flex items-center justify-center gap-2 px-4 py-2 text-xs font-semibold text-white bg-amber-600 hover:bg-amber-700 rounded-md transition-colors"
              >
                <Square className="w-3.5 h-3.5" />
                Stop After Epoch
              </button>
            ) : (
              <button
                type="button"
                onClick={onStartTraining}
                className="flex-1 inline-flex items-center justify-center gap-2 px-4 py-2 text-xs font-semibold text-white bg-sky-600 hover:bg-sky-700 rounded-md transition-colors"
              >
                <Play className="w-3.5 h-3.5" />
                {history.length > 0 ? 'Retrain CNN' : 'Start Training'}
              </button>
            )}
            <button
              type="button"
              disabled={isTraining}
              onClick={onResetModel}
              title="Reset network weights"
              className="inline-flex items-center justify-center p-2 text-slate-600 hover:text-slate-900 border border-slate-200 rounded-md hover:bg-slate-50 disabled:opacity-50"
            >
              <RotateCcw className="w-4 h-4" />
            </button>
          </div>

          {/* Progress Bar */}
          <div className="space-y-1.5">
            <div className="flex justify-between text-xs font-mono tabular-nums text-slate-600">
              <span>
                {isTraining
                  ? `Training Epoch ${latestEpoch ? latestEpoch.epoch + 1 : 1} / ${config.epochs}`
                  : latestEpoch
                  ? `Completed ${latestEpoch.epoch} / ${config.epochs} epochs`
                  : 'Ready to train'}
              </span>
              <span>
                {latestEpoch ? `${latestEpoch.durationMs} ms/ep` : `${config.trainSampleCount} train`}
              </span>
            </div>
            <div className="w-full h-1.5 bg-slate-100 rounded-full overflow-hidden">
              <div
                className="h-full bg-sky-600 transition-all duration-200"
                style={{
                  width: `${
                    latestEpoch ? Math.min(100, (latestEpoch.epoch / config.epochs) * 100) : 0
                  }%`,
                }}
              />
            </div>
          </div>

          {/* Decision Threshold Calibrator */}
          <div className="pt-4 border-t border-slate-100 space-y-3">
            <div className="flex items-center justify-between text-xs font-semibold text-slate-900">
              <span>Safety Decision Threshold (τ)</span>
              <span className="font-mono tabular-nums text-sky-700">
                P(occ) ≥ {decisionThreshold.toFixed(2)}
              </span>
            </div>
            <input
              type="range"
              min={0.1}
              max={0.9}
              step={0.05}
              value={decisionThreshold}
              onChange={(e) => onChangeThreshold(Number(e.target.value))}
              className="w-full lab-slider"
            />
            <p className="text-xs text-slate-500 leading-relaxed">
              Lowering τ increases <strong>Recall</strong> (fewer dangerous missed occlusions) at
              the cost of lower <strong>Precision</strong> (more conservative vehicle slowdowns).
            </p>
          </div>

          {/* 2x2 Confusion Matrix */}
          {evalMetrics && (
            <div className="pt-4 border-t border-slate-100 space-y-2.5">
              <div className="text-xs font-semibold text-slate-900">
                Occlusion Confusion Matrix (Val N={valPredictions.length})
              </div>
              <div className="grid grid-cols-2 gap-2 text-xs font-mono tabular-nums">
                <div className="p-2.5 rounded border border-emerald-200 bg-emerald-50/50">
                  <div className="text-[11px] font-sans text-emerald-800">True Positive (TP)</div>
                  <div className="text-lg font-semibold text-emerald-900 mt-0.5">
                    {evalMetrics.tp}
                  </div>
                  <div className="text-[10px] font-sans text-emerald-700">Occlusion Caught</div>
                </div>
                <div className="p-2.5 rounded border border-amber-200 bg-amber-50/50">
                  <div className="text-[11px] font-sans text-amber-800">False Positive (FP)</div>
                  <div className="text-lg font-semibold text-amber-900 mt-0.5">
                    {evalMetrics.fp}
                  </div>
                  <div className="text-[10px] font-sans text-amber-700">False Slowdown</div>
                </div>
                <div className="p-2.5 rounded border border-rose-200 bg-rose-50/60">
                  <div className="text-[11px] font-sans text-rose-800">False Negative (FN)</div>
                  <div className="text-lg font-semibold text-rose-900 mt-0.5">
                    {evalMetrics.fn}
                  </div>
                  <div className="text-[10px] font-sans text-rose-700">Missed Hazard</div>
                </div>
                <div className="p-2.5 rounded border border-slate-200 bg-slate-50">
                  <div className="text-[11px] font-sans text-slate-600">True Negative (TN)</div>
                  <div className="text-lg font-semibold text-slate-900 mt-0.5">
                    {evalMetrics.tn}
                  </div>
                  <div className="text-[10px] font-sans text-slate-500">Clean Pass</div>
                </div>
              </div>
            </div>
          )}

          {/* AV Safety Policy Outcome Summary */}
          {evalMetrics && (
            <div className="pt-4 border-t border-slate-100 space-y-2 text-xs">
              <div className="font-semibold text-slate-900">Autonomous Driving Policy Impact</div>
              <div className="flex items-center justify-between py-1">
                <span className="inline-flex items-center gap-1.5 text-emerald-800">
                  <CheckCircle2 className="w-3.5 h-3.5" />
                  Nominal Pass (TN)
                </span>
                <span className="font-mono tabular-nums font-semibold">
                  {evalMetrics.safetyBreakdown.nominalPass}
                </span>
              </div>
              <div className="flex items-center justify-between py-1">
                <span className="inline-flex items-center gap-1.5 text-sky-800">
                  <ShieldAlert className="w-3.5 h-3.5" />
                  Flagged Caution / Slow Down (TP)
                </span>
                <span className="font-mono tabular-nums font-semibold">
                  {evalMetrics.safetyBreakdown.cautionSlowdown}
                </span>
              </div>
              <div className="flex items-center justify-between py-1">
                <span className="inline-flex items-center gap-1.5 text-rose-800">
                  <AlertTriangle className="w-3.5 h-3.5" />
                  Critical Missed Occlusion (FN)
                </span>
                <span className="font-mono tabular-nums font-semibold">
                  {evalMetrics.safetyBreakdown.missedOcclusionHazard}
                </span>
              </div>
            </div>
          )}
        </aside>

        {/* Right Telemetry Charts & Validation Sample Audit */}
        <section className="lg:col-span-8 space-y-6">
          <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
            {/* Training / Validation Time-Series Chart */}
            <div className="xl:col-span-7 bg-white border border-slate-200 rounded-lg p-5">
              <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-slate-100">
                <h3 className="text-sm font-semibold text-slate-900">
                  {chartTab === 'metrics'
                    ? 'Validation Precision, Recall & Sign Accuracy'
                    : 'Multi-Task Loss Convergence'}
                </h3>
                <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-md">
                  <button
                    type="button"
                    onClick={() => setChartTab('metrics')}
                    className={`px-2.5 py-1 text-xs font-medium rounded transition-colors ${
                      chartTab === 'metrics'
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    Precision / Recall
                  </button>
                  <button
                    type="button"
                    onClick={() => setChartTab('loss')}
                    className={`px-2.5 py-1 text-xs font-medium rounded transition-colors ${
                      chartTab === 'loss'
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    Loss Curves
                  </button>
                </div>
              </div>

              <div className="mt-3">
                <LossCurveChart history={history} mode={chartTab} />
              </div>

              {/* Legend */}
              <div className="mt-3 flex flex-wrap items-center gap-4 text-[11px] text-slate-600">
                {chartTab === 'metrics' ? (
                  <>
                    <span className="inline-flex items-center gap-1.5">
                      <span className="w-3 h-0.5 bg-sky-600 inline-block" /> Val Sign Acc
                    </span>
                    <span className="inline-flex items-center gap-1.5">
                      <span className="w-3 h-0.5 bg-emerald-600 inline-block" /> Occ Precision
                    </span>
                    <span className="inline-flex items-center gap-1.5">
                      <span className="w-3 h-0.5 bg-amber-600 inline-block" /> Occ Recall
                    </span>
                    <span className="inline-flex items-center gap-1.5">
                      <span className="w-3 h-0.5 border-t-2 border-dashed border-slate-900 inline-block" />{' '}
                      Occ F1
                    </span>
                  </>
                ) : (
                  <>
                    <span className="inline-flex items-center gap-1.5">
                      <span className="w-3 h-0.5 bg-slate-900 inline-block" /> Train Total Loss
                    </span>
                    <span className="inline-flex items-center gap-1.5">
                      <span className="w-3 h-0.5 border-t-2 border-dashed border-sky-600 inline-block" />{' '}
                      Val Total Loss
                    </span>
                    <span className="inline-flex items-center gap-1.5">
                      <span className="w-3 h-0.5 bg-slate-500 inline-block" /> Sign CE Loss
                    </span>
                    <span className="inline-flex items-center gap-1.5">
                      <span className="w-3 h-0.5 bg-amber-600 inline-block" /> Occlusion BCE Loss
                    </span>
                  </>
                )}
              </div>
            </div>

            {/* Precision-Recall Curve */}
            <div className="xl:col-span-5 bg-white border border-slate-200 rounded-lg p-5">
              <div className="pb-3 border-b border-slate-100">
                <h3 className="text-sm font-semibold text-slate-900">
                  Precision-Recall Operating Curve
                </h3>
                <p className="text-xs text-slate-500 mt-0.5">
                  Click any node to set threshold τ
                </p>
              </div>
              <div className="mt-3">
                <PRCurveChart
                  prCurve={evalMetrics?.prCurve ?? []}
                  activeThreshold={decisionThreshold}
                  prAuc={evalMetrics?.prAuc ?? 0}
                  onSelectThreshold={onChangeThreshold}
                />
              </div>
            </div>
          </div>

          {/* Validation Prediction Audit Table/Grid */}
          <div className="bg-white border border-slate-200 rounded-lg p-5">
            <div className="flex flex-wrap items-center justify-between gap-3 pb-4 border-b border-slate-100">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  Validation Prediction & Failure Mode Audit
                </h3>
                <p className="text-xs text-slate-500 mt-0.5">
                  Inspect how occlusion affects sign classification and verify detection errors.
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-1 p-1 bg-slate-100 rounded-md">
                {(
                  [
                    { id: 'all', label: 'All' },
                    { id: 'fn', label: `Missed Occ (${evalMetrics?.fn ?? 0})` },
                    { id: 'fp', label: `False Alerts (${evalMetrics?.fp ?? 0})` },
                    { id: 'cls_err', label: 'Class Errors' },
                    { id: 'tp', label: `Caught (${evalMetrics?.tp ?? 0})` },
                  ] as const
                ).map((tab) => (
                  <button
                    key={tab.id}
                    type="button"
                    onClick={() => setAuditFilter(tab.id)}
                    className={`px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap ${
                      auditFilter === tab.id
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {tab.label}
                  </button>
                ))}
              </div>
            </div>

            {valPredictions.length === 0 ? (
              <div className="py-10 text-center text-xs text-slate-500">
                Run training to populate per-sample validation predictions and failure mode audits.
              </div>
            ) : filteredAuditSamples.length === 0 ? (
              <div className="py-10 text-center text-xs text-slate-500">
                No validation samples match this filter at threshold τ={decisionThreshold.toFixed(2)}.
              </div>
            ) : (
              <div className="mt-4 grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-3 gap-3 max-h-[360px] overflow-y-auto pr-1">
                {filteredAuditSamples.slice(0, 24).map((p) => {
                  const predOcc = p.predictedOcclusionProb >= decisionThreshold;
                  const clsMatch = p.predictedClassIndex === p.classIndex;
                  const isFN = !predOcc && p.actualOccluded;
                  const isFP = predOcc && !p.actualOccluded;
                  return (
                    <button
                      key={p.sampleId}
                      type="button"
                      onClick={() => onOpenInferenceWithSample(p.sampleId)}
                      className="text-left p-2.5 rounded border border-slate-200 hover:border-sky-400 bg-white transition-colors flex items-start gap-3"
                    >
                      <img
                        src={p.previewDataUrl}
                        alt={p.className}
                        referrerPolicy="no-referrer"
                        className="w-14 h-14 rounded border border-slate-200 object-cover shrink-0"
                      />
                      <div className="min-w-0 flex-1 text-xs space-y-1">
                        <div className="flex items-center justify-between gap-1">
                          <span className="font-semibold text-slate-900 truncate">
                            {p.predictedClassName}
                          </span>
                          <span
                            className={`font-mono tabular-nums text-[11px] shrink-0 ${
                              clsMatch ? 'text-emerald-700' : 'text-rose-700'
                            }`}
                          >
                            {clsMatch ? 'OK' : `GT: ${p.className}`}
                          </span>
                        </div>
                        <div className="font-mono tabular-nums text-[11px] text-slate-500">
                          P(occ)={(p.predictedOcclusionProb * 100).toFixed(0)}% · GT=
                          {(p.actualOcclusionRatio * 100).toFixed(0)}%
                        </div>
                        <div
                          className={`text-[11px] font-medium ${
                            isFN
                              ? 'text-rose-700'
                              : isFP
                              ? 'text-amber-700'
                              : predOcc
                              ? 'text-sky-700'
                              : 'text-emerald-700'
                          }`}
                        >
                          {isFN
                            ? '✖ Missed Occlusion (FN)'
                            : isFP
                            ? '▲ False Alert (FP)'
                            : predOcc
                            ? '▲ Occluded Flagged (TP)'
                            : '● Nominal Clear (TN)'}
                        </div>
                      </div>
                    </button>
                  );
                })}
              </div>
            )}
          </div>
        </section>
      </div>
    </div>
  );
};
