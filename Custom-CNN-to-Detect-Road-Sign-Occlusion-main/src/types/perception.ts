export type OccluderType = 'none' | 'leaves' | 'mud' | 'graffiti' | 'mixed';

export type SignCategory = 'Prohibitory' | 'Priority' | 'Mandatory' | 'Danger';

export interface SignClassDef {
  id: number;
  gtsrbClassId: number;
  code: string;
  name: string;
  category: SignCategory;
  shape: 'circle' | 'octagon' | 'triangle-down' | 'triangle-up' | 'diamond';
}

export interface RenderSampleOptions {
  classIndex: number;
  occluderType: OccluderType;
  targetCoverage: number; // 0 to 0.85
  seed?: number;
  size?: number; // Output display size (e.g. 128), CNN tensor is downsampled to 32x32
  perspectiveJitter?: number; // 0 to 1
  brightnessJitter?: number; // 0 to 1
  noiseLevel?: number; // 0 to 1
  occlusionThreshold?: number; // Coverage ratio threshold to mark ground-truth occluded (default 0.15)
}

export interface GeneratedSample {
  id: string;
  split: 'train' | 'val';
  classIndex: number;
  className: string;
  classCode: string;
  occluderType: OccluderType;
  occlusionRatio: number; // Exact fraction [0, 1] of sign foreground pixels covered
  isOccluded: boolean; // Ground truth binary label
  previewDataUrl: string; // Crisp 96x96 or 128x128 preview
  maskOverlayDataUrl: string; // Visualizes sign foreground vs occluded pixels
  tensorPixels: Float32Array; // Flattened 32 * 32 * 3 normalized [0, 1]
}

export interface ModelConfig {
  inputSize: 32;
  numConvBlocks: 2 | 3 | 4;
  baseFilters: 16 | 24 | 32;
  dropoutRate: number;
  learningRate: number;
  batchSize: 16 | 32;
  epochs: number;
  clsLossWeight: number;
  occLossWeight: number;
  occlusionLabelThreshold: number;
  trainSampleCount: number;
  valSampleCount: number;
}

export interface EpochMetrics {
  epoch: number;
  totalLoss: number;
  clsLoss: number;
  occLoss: number;
  valTotalLoss: number;
  clsAcc: number;
  valClsAcc: number;
  occPrecision: number;
  occRecall: number;
  occF1: number;
  valOccPrecision: number;
  valOccRecall: number;
  valOccF1: number;
  durationMs: number;
}

export interface SamplePrediction {
  sampleId: string;
  classIndex: number;
  className: string;
  predictedClassIndex: number;
  predictedClassName: string;
  classConfidence: number;
  top3Classes: { classIndex: number; className: string; prob: number }[];
  actualOccluded: boolean;
  actualOcclusionRatio: number;
  predictedOcclusionProb: number;
  occluderType: OccluderType;
  previewDataUrl: string;
}

export interface PRPoint {
  threshold: number;
  precision: number;
  recall: number;
  f1: number;
}

export interface EvaluationMetrics {
  threshold: number;
  tp: number;
  fp: number;
  tn: number;
  fn: number;
  precision: number;
  recall: number;
  f1: number;
  specificity: number;
  prAuc: number;
  cleanClsAcc: number;
  occludedClsAcc: number;
  overallClsAcc: number;
  prCurve: PRPoint[];
  safetyBreakdown: {
    nominalPass: number;
    cautionSlowdown: number;
    missedOcclusionHazard: number;
    falseAlarmSlowdown: number;
  };
}

export interface LayerSummary {
  name: string;
  type: string;
  outputShape: string;
  params: number;
  branch: 'backbone' | 'classification' | 'occlusion';
}

export interface LiveInspectionResult {
  top3Classes: { classIndex: number; className: string; classCode: string; prob: number }[];
  occlusionProb: number;
  saliencyDataUrl: string;
  featureMaps: string[]; // Up to 6 Conv1 activation thumbnails
}
