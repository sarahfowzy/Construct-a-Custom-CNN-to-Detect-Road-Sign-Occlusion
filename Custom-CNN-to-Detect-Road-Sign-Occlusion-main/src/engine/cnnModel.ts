import * as tf from '@tensorflow/tfjs';
import type {
  EpochMetrics,
  EvaluationMetrics,
  GeneratedSample,
  LayerSummary,
  LiveInspectionResult,
  ModelConfig,
  PRPoint,
  SamplePrediction,
} from '../types/perception';
import { CNN_INPUT_SIZE, GTSRB_CLASSES, canvasToNormalizedTensorArray } from './signRenderer';

export function describeModelArchitecture(config: ModelConfig): {
  layers: LayerSummary[];
  totalParams: number;
} {
  const layers: LayerSummary[] = [];
  let spatial: number = config.inputSize;
  let inChannels = 3;
  let totalParams = 0;

  layers.push({
    name: 'input_rgb',
    type: 'InputLayer',
    outputShape: `[B, ${spatial}, ${spatial}, 3]`,
    params: 0,
    branch: 'backbone',
  });

  for (let i = 0; i < config.numConvBlocks; i++) {
    const filters = config.baseFilters * Math.pow(2, i);
    const convParams = (3 * 3 * inChannels + 1) * filters;
    totalParams += convParams;
    layers.push({
      name: `conv_block_${i + 1}_conv`,
      type: `Conv2D (${filters} × 3×3, ReLU)`,
      outputShape: `[B, ${spatial}, ${spatial}, ${filters}]`,
      params: convParams,
      branch: 'backbone',
    });

    const bnParams = filters * 4;
    totalParams += bnParams;
    layers.push({
      name: `conv_block_${i + 1}_bn`,
      type: 'BatchNormalization',
      outputShape: `[B, ${spatial}, ${spatial}, ${filters}]`,
      params: bnParams,
      branch: 'backbone',
    });

    spatial = Math.max(2, Math.floor(spatial / 2));
    layers.push({
      name: `conv_block_${i + 1}_pool`,
      type: 'MaxPooling2D (2×2)',
      outputShape: `[B, ${spatial}, ${spatial}, ${filters}]`,
      params: 0,
      branch: 'backbone',
    });

    inChannels = filters;
  }

  const flattenedDim = spatial * spatial * inChannels;
  layers.push({
    name: 'shared_flatten',
    type: 'Flatten',
    outputShape: `[B, ${flattenedDim}]`,
    params: 0,
    branch: 'backbone',
  });

  const sharedDenseUnits = 128;
  const denseParams = (flattenedDim + 1) * sharedDenseUnits;
  totalParams += denseParams;
  layers.push({
    name: 'shared_latent_fc',
    type: `Dense (${sharedDenseUnits}, ReLU) + Dropout(${config.dropoutRate.toFixed(2)})`,
    outputShape: `[B, ${sharedDenseUnits}]`,
    params: denseParams,
    branch: 'backbone',
  });

  const numClasses = GTSRB_CLASSES.length;
  const clsHeadParams = (sharedDenseUnits + 1) * numClasses;
  totalParams += clsHeadParams;
  layers.push({
    name: 'sign_class',
    type: `Head A: Dense (${numClasses}, Softmax)`,
    outputShape: `[B, ${numClasses}]`,
    params: clsHeadParams,
    branch: 'classification',
  });

  const occHiddenUnits = 32;
  const occHiddenParams = (sharedDenseUnits + 1) * occHiddenUnits;
  const occOutParams = occHiddenUnits + 1;
  totalParams += occHiddenParams + occOutParams;
  layers.push({
    name: 'occlusion_hidden',
    type: `Head B: Dense (${occHiddenUnits}, ReLU)`,
    outputShape: `[B, ${occHiddenUnits}]`,
    params: occHiddenParams,
    branch: 'occlusion',
  });
  layers.push({
    name: 'occlusion_prob',
    type: 'Head B: Dense (1, Sigmoid)',
    outputShape: '[B, 1]',
    params: occOutParams,
    branch: 'occlusion',
  });

  return { layers, totalParams };
}

export function buildDualHeadCNN(config: ModelConfig): tf.LayersModel {
  const input = tf.input({ shape: [config.inputSize, config.inputSize, 3], name: 'input_rgb' });
  let x: tf.SymbolicTensor = input;

  for (let i = 0; i < config.numConvBlocks; i++) {
    const filters = config.baseFilters * Math.pow(2, i);
    x = tf.layers
      .conv2d({
        filters,
        kernelSize: 3,
        padding: 'same',
        activation: 'relu',
        kernelInitializer: 'heNormal',
        name: `conv_${i + 1}`,
      })
      .apply(x) as tf.SymbolicTensor;

    x = tf.layers
      .batchNormalization({
        name: `bn_${i + 1}`,
      })
      .apply(x) as tf.SymbolicTensor;

    x = tf.layers
      .maxPooling2d({
        poolSize: [2, 2],
        strides: [2, 2],
        name: `pool_${i + 1}`,
      })
      .apply(x) as tf.SymbolicTensor;

    if (config.dropoutRate > 0 && i >= 1) {
      x = tf.layers
        .dropout({
          rate: Math.min(0.3, config.dropoutRate * 0.5),
          name: `spatial_drop_${i + 1}`,
        })
        .apply(x) as tf.SymbolicTensor;
    }
  }

  x = tf.layers.flatten({ name: 'shared_flatten' }).apply(x) as tf.SymbolicTensor;
  x = tf.layers
    .dense({
      units: 128,
      activation: 'relu',
      kernelInitializer: 'heNormal',
      name: 'shared_latent',
    })
    .apply(x) as tf.SymbolicTensor;

  x = tf.layers
    .dropout({
      rate: config.dropoutRate,
      name: 'shared_dropout',
    })
    .apply(x) as tf.SymbolicTensor;

  // Output Head 1: Traffic Sign Classification (12-way Softmax)
  const signClassHead = tf.layers
    .dense({
      units: GTSRB_CLASSES.length,
      activation: 'softmax',
      name: 'sign_class',
    })
    .apply(x) as tf.SymbolicTensor;

  // Output Head 2: Binary Occlusion Detection (Sigmoid)
  const occHidden = tf.layers
    .dense({
      units: 32,
      activation: 'relu',
      kernelInitializer: 'heNormal',
      name: 'occlusion_hidden',
    })
    .apply(x) as tf.SymbolicTensor;

  const occlusionHead = tf.layers
    .dense({
      units: 1,
      activation: 'sigmoid',
      name: 'occlusion_prob',
    })
    .apply(occHidden) as tf.SymbolicTensor;

  const model = tf.model({
    inputs: input,
    outputs: [signClassHead, occlusionHead],
    name: 'dual_head_sign_occlusion_cnn',
  });

  model.compile({
    optimizer: tf.train.adam(config.learningRate),
    loss: {
      sign_class: (yTrue: tf.Tensor, yPred: tf.Tensor) =>
        tf.metrics.categoricalCrossentropy(yTrue, yPred).mean().mul(config.clsLossWeight),
      occlusion_prob: (yTrue: tf.Tensor, yPred: tf.Tensor) =>
        tf.metrics.binaryCrossentropy(yTrue, yPred).mean().mul(config.occLossWeight),
    },
    metrics: ['accuracy'],
  });

  return model;
}

function samplesToTensors(samples: GeneratedSample[]): {
  xs: tf.Tensor4D;
  ysCls: tf.Tensor2D;
  ysOcc: tf.Tensor2D;
} {
  const n = samples.length;
  const numClasses = GTSRB_CLASSES.length;
  const xBuffer = new Float32Array(n * CNN_INPUT_SIZE * CNN_INPUT_SIZE * 3);
  const clsBuffer = new Float32Array(n * numClasses);
  const occBuffer = new Float32Array(n);

  const stride = CNN_INPUT_SIZE * CNN_INPUT_SIZE * 3;
  for (let i = 0; i < n; i++) {
    const s = samples[i];
    xBuffer.set(s.tensorPixels, i * stride);
    clsBuffer[i * numClasses + s.classIndex] = 1;
    occBuffer[i] = s.isOccluded ? 1 : 0;
  }

  return {
    xs: tf.tensor4d(xBuffer, [n, CNN_INPUT_SIZE, CNN_INPUT_SIZE, 3]),
    ysCls: tf.tensor2d(clsBuffer, [n, numClasses]),
    ysOcc: tf.tensor2d(occBuffer, [n, 1]),
  };
}

export async function evaluateModelOnSamples(
  model: tf.LayersModel,
  samples: GeneratedSample[]
): Promise<{
  predictions: SamplePrediction[];
  clsAcc: number;
  occPrecision: number;
  occRecall: number;
  occF1: number;
  valTotalLoss: number;
}> {
  if (samples.length === 0) {
    return {
      predictions: [],
      clsAcc: 0,
      occPrecision: 0,
      occRecall: 0,
      occF1: 0,
      valTotalLoss: 0,
    };
  }

  const { xs, ysCls, ysOcc } = samplesToTensors(samples);
  const [clsOut, occOut] = model.predict(xs) as [tf.Tensor2D, tf.Tensor2D];

  const clsProbs = await clsOut.data();
  const occProbs = await occOut.data();

  // Compute validation losses cleanly
  const evalOut = model.evaluate(xs, [ysCls, ysOcc], { batchSize: 32 }) as tf.Scalar[];
  const valTotalLoss = Number((await evalOut[0].data())[0]);

  evalOut.forEach((t) => t.dispose());
  xs.dispose();
  ysCls.dispose();
  ysOcc.dispose();
  clsOut.dispose();
  occOut.dispose();

  const numClasses = GTSRB_CLASSES.length;
  const predictions: SamplePrediction[] = [];
  let correctCls = 0;
  let tp = 0;
  let fp = 0;
  let fn = 0;

  for (let i = 0; i < samples.length; i++) {
    const sample = samples[i];
    const probsSlice = Array.from(clsProbs.slice(i * numClasses, (i + 1) * numClasses));
    const ranked = probsSlice
      .map((prob, idx) => ({
        classIndex: idx,
        className: GTSRB_CLASSES[idx].name,
        prob,
      }))
      .sort((a, b) => b.prob - a.prob);

    const top = ranked[0];
    if (top.classIndex === sample.classIndex) correctCls++;

    const pOcc = occProbs[i];
    const predOcc = pOcc >= 0.5;
    if (predOcc && sample.isOccluded) tp++;
    else if (predOcc && !sample.isOccluded) fp++;
    else if (!predOcc && sample.isOccluded) fn++;

    predictions.push({
      sampleId: sample.id,
      classIndex: sample.classIndex,
      className: sample.className,
      predictedClassIndex: top.classIndex,
      predictedClassName: top.className,
      classConfidence: top.prob,
      top3Classes: ranked.slice(0, 3),
      actualOccluded: sample.isOccluded,
      actualOcclusionRatio: sample.occlusionRatio,
      predictedOcclusionProb: pOcc,
      occluderType: sample.occluderType,
      previewDataUrl: sample.previewDataUrl,
    });
  }

  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;

  return {
    predictions,
    clsAcc: correctCls / samples.length,
    occPrecision: precision,
    occRecall: recall,
    occF1: f1,
    valTotalLoss,
  };
}

export async function trainDualHeadCNN(
  model: tf.LayersModel,
  trainSamples: GeneratedSample[],
  valSamples: GeneratedSample[],
  config: ModelConfig,
  callbacks: {
    onEpochEnd: (metrics: EpochMetrics, valPredictions: SamplePrediction[]) => void;
    shouldStop: () => boolean;
  }
): Promise<SamplePrediction[]> {
  await tf.ready();
  const { xs, ysCls, ysOcc } = samplesToTensors(trainSamples);
  let latestValPredictions: SamplePrediction[] = [];

  try {
    for (let epoch = 1; epoch <= config.epochs; epoch++) {
      if (callbacks.shouldStop()) break;
      const t0 = performance.now();

      const history = await model.fit(xs, [ysCls, ysOcc], {
        epochs: 1,
        batchSize: config.batchSize,
        shuffle: true,
        verbose: 0,
      });

      const logs = history.history;
      const totalLoss = Number(logs.loss?.[0] ?? 0);
      const clsLoss = Number(logs.sign_class_loss?.[0] ?? 0);
      const occLoss = Number(logs.occlusion_prob_loss?.[0] ?? 0);
      const clsAcc = Number(logs.sign_class_acc?.[0] ?? logs.sign_class_accuracy?.[0] ?? 0);

      // Evaluate train precision/recall quickly on a subset (or all train samples) and full validation split
      const trainEval = await evaluateModelOnSamples(model, trainSamples.slice(0, Math.min(96, trainSamples.length)));
      const valEval = await evaluateModelOnSamples(model, valSamples);
      latestValPredictions = valEval.predictions;

      const durationMs = Math.round(performance.now() - t0);

      callbacks.onEpochEnd(
        {
          epoch,
          totalLoss,
          clsLoss,
          occLoss,
          valTotalLoss: valEval.valTotalLoss,
          clsAcc,
          valClsAcc: valEval.clsAcc,
          occPrecision: trainEval.occPrecision,
          occRecall: trainEval.occRecall,
          occF1: trainEval.occF1,
          valOccPrecision: valEval.occPrecision,
          valOccRecall: valEval.occRecall,
          valOccF1: valEval.occF1,
          durationMs,
        },
        latestValPredictions
      );

      await tf.nextFrame();
    }
  } finally {
    xs.dispose();
    ysCls.dispose();
    ysOcc.dispose();
  }

  return latestValPredictions;
}

/**
 * Computes Precision, Recall, F1, Confusion Matrix, PR Curve, PR-AUC,
 * Clean vs Occluded Sign Accuracy, and Autonomous Vehicle safety policy outcomes at any threshold τ.
 */
export function computeEvaluationAtThreshold(
  predictions: SamplePrediction[],
  threshold: number
): EvaluationMetrics {
  let tp = 0;
  let fp = 0;
  let tn = 0;
  let fn = 0;
  let cleanCorrect = 0;
  let cleanTotal = 0;
  let occCorrect = 0;
  let occTotal = 0;

  let nominalPass = 0;
  let cautionSlowdown = 0;
  let missedOcclusionHazard = 0;
  let falseAlarmSlowdown = 0;

  for (const p of predictions) {
    const predOcc = p.predictedOcclusionProb >= threshold;
    const isClsCorrect = p.predictedClassIndex === p.classIndex;

    if (p.actualOccluded) {
      occTotal++;
      if (isClsCorrect) occCorrect++;
    } else {
      cleanTotal++;
      if (isClsCorrect) cleanCorrect++;
    }

    if (predOcc && p.actualOccluded) {
      tp++;
      cautionSlowdown++;
    } else if (predOcc && !p.actualOccluded) {
      fp++;
      falseAlarmSlowdown++;
    } else if (!predOcc && p.actualOccluded) {
      fn++;
      missedOcclusionHazard++;
    } else {
      tn++;
      nominalPass++;
    }
  }

  const precision = tp + fp > 0 ? tp / (tp + fp) : 1;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
  const specificity = tn + fp > 0 ? tn / (tn + fp) : 1;

  // Sweep thresholds for PR Curve & PR-AUC
  const prCurve: PRPoint[] = [];
  for (let i = 1; i <= 19; i++) {
    const t = Number((i * 0.05).toFixed(2));
    let tTp = 0;
    let tFp = 0;
    let tFn = 0;
    for (const p of predictions) {
      const po = p.predictedOcclusionProb >= t;
      if (po && p.actualOccluded) tTp++;
      else if (po && !p.actualOccluded) tFp++;
      else if (!po && p.actualOccluded) tFn++;
    }
    const pr = tTp + tFp > 0 ? tTp / (tTp + tFp) : 1;
    const rc = tTp + tFn > 0 ? tTp / (tTp + tFn) : 0;
    const tf1 = pr + rc > 0 ? (2 * pr * rc) / (pr + rc) : 0;
    prCurve.push({ threshold: t, precision: pr, recall: rc, f1: tf1 });
  }

  // Trapezoidal PR-AUC sorted by recall ascending
  const sorted = [...prCurve].sort((a, b) => a.recall - b.recall);
  let prAuc = 0;
  for (let i = 1; i < sorted.length; i++) {
    const dR = sorted[i].recall - sorted[i - 1].recall;
    const avgP = (sorted[i].precision + sorted[i - 1].precision) / 2;
    prAuc += dR * avgP;
  }

  return {
    threshold,
    tp,
    fp,
    tn,
    fn,
    precision,
    recall,
    f1,
    specificity,
    prAuc: Math.min(1, Math.max(0, prAuc)),
    cleanClsAcc: cleanTotal > 0 ? cleanCorrect / cleanTotal : 0,
    occludedClsAcc: occTotal > 0 ? occCorrect / occTotal : 0,
    overallClsAcc: predictions.length > 0 ? (cleanCorrect + occCorrect) / predictions.length : 0,
    prCurve,
    safetyBreakdown: {
      nominalPass,
      cautionSlowdown,
      missedOcclusionHazard,
      falseAlarmSlowdown,
    },
  };
}

/**
 * Inspects a single input canvas using the trained Dual-Head CNN:
 * returns top-3 class probabilities, occlusion probability, gradient saliency map, and Conv1 feature maps.
 */
export async function inspectCanvasWithModel(
  model: tf.LayersModel,
  sourceCanvas: HTMLCanvasElement
): Promise<LiveInspectionResult> {
  const norm = canvasToNormalizedTensorArray(sourceCanvas);
  const inputTensor = tf.tensor4d(norm, [1, CNN_INPUT_SIZE, CNN_INPUT_SIZE, 3]);

  const [clsOut, occOut] = model.predict(inputTensor) as [tf.Tensor2D, tf.Tensor2D];
  const clsArr = Array.from(await clsOut.data());
  const occProb = Number((await occOut.data())[0]);
  clsOut.dispose();
  occOut.dispose();

  const top3Classes = clsArr
    .map((prob, idx) => ({
      classIndex: idx,
      className: GTSRB_CLASSES[idx].name,
      classCode: GTSRB_CLASSES[idx].code,
      prob,
    }))
    .sort((a, b) => b.prob - a.prob)
    .slice(0, 3);

  // Gradient Saliency Map w.r.t. Occlusion Head (or Class Head when clean)
  let saliencyDataUrl = '';
  try {
    const gradTensor = tf.tidy(() => {
      const gradFn = tf.grad((inp: tf.Tensor) => {
        const outs = model.apply(inp, { training: false }) as tf.Tensor[];
        // Combine occlusion head sensitivity for diagnostic visibility
        return outs[1].sum();
      });
      const grads = gradFn(inputTensor) as tf.Tensor4D;
      // Reduce across RGB channels via max abs
      return grads.abs().max(3).squeeze([0]); // [32, 32]
    });

    const gradVals = await gradTensor.data();
    gradTensor.dispose();

    let maxVal = 1e-6;
    for (let i = 0; i < gradVals.length; i++) {
      if (gradVals[i] > maxVal) maxVal = gradVals[i];
    }

    const salCanvas = document.createElement('canvas');
    salCanvas.width = CNN_INPUT_SIZE;
    salCanvas.height = CNN_INPUT_SIZE;
    const sCtx = salCanvas.getContext('2d')!;
    const imgData = sCtx.createImageData(CNN_INPUT_SIZE, CNN_INPUT_SIZE);
    for (let i = 0; i < gradVals.length; i++) {
      const v = Math.min(1, gradVals[i] / maxVal);
      // Precision Cyan -> Amber -> Rose thermal ramp
      const r = Math.round(v < 0.5 ? v * 2 * 245 : 245);
      const g = Math.round(v < 0.5 ? 180 + v * 70 : (1 - (v - 0.5) * 2) * 180);
      const b = Math.round(v < 0.5 ? 235 - v * 200 : 40);
      const p = i * 4;
      imgData.data[p] = r;
      imgData.data[p + 1] = g;
      imgData.data[p + 2] = b;
      imgData.data[p + 3] = Math.round(40 + v * 215);
    }
    sCtx.putImageData(imgData, 0, 0);
    saliencyDataUrl = salCanvas.toDataURL('image/png');
  } catch {
    saliencyDataUrl = '';
  }

  // Extract first 6 Conv1 Feature Maps
  const featureMaps: string[] = [];
  try {
    const convLayer = model.getLayer('conv_1');
    const featModel = tf.model({ inputs: model.inputs, outputs: convLayer.output as tf.SymbolicTensor });
    const featTensor = featModel.predict(inputTensor) as tf.Tensor4D; // [1, 32, 32, filters]
    const shape = featTensor.shape;
    const numFilters = Math.min(6, shape[3]);
    const featData = await featTensor.data();
    featTensor.dispose();

    for (let f = 0; f < numFilters; f++) {
      let fMax = 1e-5;
      for (let y = 0; y < CNN_INPUT_SIZE; y++) {
        for (let x = 0; x < CNN_INPUT_SIZE; x++) {
          const val = featData[(y * CNN_INPUT_SIZE + x) * shape[3] + f];
          if (val > fMax) fMax = val;
        }
      }
      const fCanvas = document.createElement('canvas');
      fCanvas.width = CNN_INPUT_SIZE;
      fCanvas.height = CNN_INPUT_SIZE;
      const fCtx = fCanvas.getContext('2d')!;
      const img = fCtx.createImageData(CNN_INPUT_SIZE, CNN_INPUT_SIZE);
      for (let y = 0; y < CNN_INPUT_SIZE; y++) {
        for (let x = 0; x < CNN_INPUT_SIZE; x++) {
          const idx = y * CNN_INPUT_SIZE + x;
          const v = Math.min(1, Math.max(0, featData[idx * shape[3] + f] / fMax));
          const p = idx * 4;
          img.data[p] = Math.round(15 + v * 14);
          img.data[p + 1] = Math.round(23 + v * 165);
          img.data[p + 2] = Math.round(42 + v * 210);
          img.data[p + 3] = 255;
        }
      }
      fCtx.putImageData(img, 0, 0);
      featureMaps.push(fCanvas.toDataURL('image/png'));
    }
  } catch {
    // Ignore if layer inspection fails
  }

  inputTensor.dispose();

  return {
    top3Classes,
    occlusionProb: occProb,
    saliencyDataUrl,
    featureMaps,
  };
}
