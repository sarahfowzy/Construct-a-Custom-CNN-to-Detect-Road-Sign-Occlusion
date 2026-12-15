import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import * as tf from '@tensorflow/tfjs';
import type {
  EpochMetrics,
  GeneratedSample,
  ModelConfig,
  SamplePrediction,
} from './types/perception';
import { generateSyntheticGtsrbSplit } from './engine/signRenderer';
import {
  buildDualHeadCNN,
  computeEvaluationAtThreshold,
  evaluateModelOnSamples,
  trainDualHeadCNN,
} from './engine/cnnModel';
import { TopBar, WorkspaceTab } from './components/TopBar';
import { DatasetOcclusionStudio } from './components/DatasetOcclusionStudio';
import { ArchitectureBlueprint } from './components/ArchitectureBlueprint';
import { TrainingEvalConsole } from './components/TrainingEvalConsole';
import { LiveInferenceLab } from './components/LiveInferenceLab';
import { CodeExportView } from './components/CodeExportView';

const INITIAL_CONFIG: ModelConfig = {
  inputSize: 32,
  numConvBlocks: 3,
  baseFilters: 16,
  dropoutRate: 0.25,
  learningRate: 0.0015,
  batchSize: 32,
  epochs: 15,
  clsLossWeight: 1.0,
  occLossWeight: 1.2,
  occlusionLabelThreshold: 0.15,
  trainSampleCount: 240,
  valSampleCount: 96,
};

export default function App() {
  const [activeTab, setActiveTab] = useState<WorkspaceTab>('training');
  const [config, setConfig] = useState<ModelConfig>(INITIAL_CONFIG);
  const [datasetSeed, setDatasetSeed] = useState<number>(2026);
  const [decisionThreshold, setDecisionThreshold] = useState<number>(0.5);

  const [trainSamples, setTrainSamples] = useState<GeneratedSample[]>([]);
  const [valSamples, setValSamples] = useState<GeneratedSample[]>([]);

  const [isTraining, setIsTraining] = useState(false);
  const [hasTrained, setHasTrained] = useState(false);
  const [history, setHistory] = useState<EpochMetrics[]>([]);
  const [valPredictions, setValPredictions] = useState<SamplePrediction[]>([]);
  const [tfBackend, setTfBackend] = useState<string>('initializing');
  const [inferenceSeedClass, setInferenceSeedClass] = useState<number | undefined>(undefined);

  const modelRef = useRef<tf.LayersModel | null>(null);
  const stopFlagRef = useRef<boolean>(false);

  // Generate GTSRB + synthetic occlusion dataset whenever size, threshold, or seed changes
  useEffect(() => {
    const train = generateSyntheticGtsrbSplit(
      config.trainSampleCount,
      'train',
      config.occlusionLabelThreshold,
      datasetSeed
    );
    const val = generateSyntheticGtsrbSplit(
      config.valSampleCount,
      'val',
      config.occlusionLabelThreshold,
      datasetSeed
    );
    setTrainSamples(train);
    setValSamples(val);
  }, [
    config.trainSampleCount,
    config.valSampleCount,
    config.occlusionLabelThreshold,
    datasetSeed,
  ]);

  // Build / rebuild TensorFlow.js Dual-Head CNN when architectural parameters change
  const rebuildModel = useCallback(
    async (currentValSamples: GeneratedSample[]) => {
      if (modelRef.current) {
        modelRef.current.dispose();
        modelRef.current = null;
      }
      await tf.ready();
      setTfBackend(tf.getBackend() ?? 'cpu');
      const nextModel = buildDualHeadCNN(config);
      modelRef.current = nextModel;
      setHistory([]);
      setHasTrained(false);

      if (currentValSamples.length > 0) {
        const baseline = await evaluateModelOnSamples(nextModel, currentValSamples);
        setValPredictions(baseline.predictions);
      }
    },
    [config]
  );

  useEffect(() => {
    if (!isTraining) {
      rebuildModel(valSamples);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [
    config.numConvBlocks,
    config.baseFilters,
    config.dropoutRate,
    config.learningRate,
    config.clsLossWeight,
    config.occLossWeight,
  ]);

  // Also run baseline evaluation once valSamples are first ready
  useEffect(() => {
    if (modelRef.current && valSamples.length > 0 && valPredictions.length === 0 && !isTraining) {
      evaluateModelOnSamples(modelRef.current, valSamples).then((res) => {
        setValPredictions(res.predictions);
      });
    }
  }, [valSamples, valPredictions.length, isTraining]);

  // Dispose TensorFlow model on unmount
  useEffect(() => {
    return () => {
      if (modelRef.current) {
        modelRef.current.dispose();
        modelRef.current = null;
      }
    };
  }, []);

  const handleUpdateConfig = useCallback((patch: Partial<ModelConfig>) => {
    setConfig((prev) => ({ ...prev, ...patch }));
  }, []);

  const handleStartTraining = useCallback(async () => {
    if (isTraining || trainSamples.length === 0 || valSamples.length === 0) return;

    setActiveTab('training');
    setIsTraining(true);
    stopFlagRef.current = false;

    await tf.ready();
    setTfBackend(tf.getBackend() ?? 'cpu');

    // Fresh model compilation on training start if already trained or missing
    if (!modelRef.current || hasTrained) {
      if (modelRef.current) modelRef.current.dispose();
      modelRef.current = buildDualHeadCNN(config);
    }

    setHistory([]);

    try {
      await trainDualHeadCNN(modelRef.current, trainSamples, valSamples, config, {
        shouldStop: () => stopFlagRef.current,
        onEpochEnd: (epochMetric, preds) => {
          setHistory((prev) => [...prev, epochMetric]);
          setValPredictions(preds);
        },
      });
      setHasTrained(true);
    } finally {
      setIsTraining(false);
    }
  }, [isTraining, trainSamples, valSamples, config, hasTrained]);

  const handleStopTraining = useCallback(() => {
    stopFlagRef.current = true;
  }, []);

  const handleResetModel = useCallback(() => {
    if (isTraining) return;
    rebuildModel(valSamples);
  }, [isTraining, rebuildModel, valSamples]);

  const evalMetrics = useMemo(() => {
    if (valPredictions.length === 0) return null;
    return computeEvaluationAtThreshold(valPredictions, decisionThreshold);
  }, [valPredictions, decisionThreshold]);

  const handleOpenInferenceWithSample = useCallback(
    (sampleId: string) => {
      const sample = valSamples.find((s) => s.id === sampleId);
      if (sample) {
        setInferenceSeedClass(sample.classIndex);
      }
      setActiveTab('inference');
    },
    [valSamples]
  );

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 text-slate-900">
      <TopBar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        isTraining={isTraining}
        onPrimaryAction={isTraining ? handleStopTraining : handleStartTraining}
      />

      {/* Compact Telemetry Ribbon */}
      <div className="bg-white border-b border-slate-200">
        <div className="max-w-[1440px] mx-auto px-6 h-10 flex flex-wrap items-center justify-between gap-4 text-xs font-mono tabular-nums text-slate-600">
          <div className="flex items-center gap-3 overflow-x-auto whitespace-nowrap">
            <span
              className={
                isTraining
                  ? 'text-sky-700 font-semibold'
                  : hasTrained
                  ? 'text-emerald-700 font-semibold'
                  : 'text-amber-700 font-semibold'
              }
            >
              {isTraining
                ? `▲ Training (${history.length}/${config.epochs})`
                : hasTrained
                ? '● Model Converged'
                : '● Untrained Baseline'}
            </span>
            <span aria-hidden="true">·</span>
            <span>Backend: TF.js {tfBackend.toUpperCase()}</span>
            <span aria-hidden="true">·</span>
            <span>
              GTSRB Split: {trainSamples.length} Train / {valSamples.length} Val
            </span>
          </div>

          <div className="hidden sm:flex items-center gap-3 whitespace-nowrap">
            <span>
              Occ Precision:{' '}
              <strong className="text-slate-900">
                {evalMetrics ? `${(evalMetrics.precision * 100).toFixed(1)}%` : '—'}
              </strong>
            </span>
            <span aria-hidden="true">·</span>
            <span>
              Occ Recall:{' '}
              <strong className="text-slate-900">
                {evalMetrics ? `${(evalMetrics.recall * 100).toFixed(1)}%` : '—'}
              </strong>
            </span>
            <span aria-hidden="true">·</span>
            <span>
              Sign Acc:{' '}
              <strong className="text-slate-900">
                {evalMetrics ? `${(evalMetrics.overallClsAcc * 100).toFixed(1)}%` : '—'}
              </strong>
            </span>
          </div>
        </div>
      </div>

      {/* Main Workspace Container */}
      <main className="flex-1 max-w-[1440px] w-full mx-auto px-6 py-6">
        {activeTab === 'dataset' && (
          <DatasetOcclusionStudio
            trainSamples={trainSamples}
            valSamples={valSamples}
            config={config}
            datasetSeed={datasetSeed}
            onUpdateConfig={handleUpdateConfig}
            onRegenerateDataset={() => setDatasetSeed((s) => s + 101)}
          />
        )}

        {activeTab === 'architecture' && (
          <ArchitectureBlueprint
            config={config}
            isTraining={isTraining}
            onUpdateConfig={handleUpdateConfig}
            onRebuildAndTrain={handleStartTraining}
          />
        )}

        {activeTab === 'training' && (
          <TrainingEvalConsole
            config={config}
            isTraining={isTraining}
            history={history}
            valPredictions={valPredictions}
            evalMetrics={evalMetrics}
            decisionThreshold={decisionThreshold}
            onChangeThreshold={setDecisionThreshold}
            onStartTraining={handleStartTraining}
            onStopTraining={handleStopTraining}
            onResetModel={handleResetModel}
            onOpenInferenceWithSample={handleOpenInferenceWithSample}
          />
        )}

        {activeTab === 'inference' && (
          <LiveInferenceLab
            model={modelRef.current}
            hasTrained={hasTrained}
            decisionThreshold={decisionThreshold}
            initialSignClass={inferenceSeedClass}
            onRequestTrain={handleStartTraining}
          />
        )}

        {activeTab === 'code' && <CodeExportView config={config} />}
      </main>
    </div>
  );
}
