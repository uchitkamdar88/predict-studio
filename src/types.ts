export type TaskType = 'regression' | 'classification';

export type InferredColumnType =
  | 'numeric'
  | 'currency'
  | 'percent'
  | 'boolean'
  | 'date'
  | 'categorical'
  | 'text'
  | 'id'
  | 'constant'
  | 'all_null';

export type StepId = 1 | 2 | 3 | 4 | 5;

export interface RawDataset {
  name: string;
  sourceLabel: string;
  fileSizeBytes: number;
  columns: string[];
  rows: Record<string, unknown>[];
  originalRowCount: number;
  originalColCount: number;
  sampledDown: boolean;
  delimiter?: string;
  encoding?: string;
  warnings: string[];
  isBmwDemo?: boolean;
}

export interface ColumnProfile {
  name: string;
  inferredType: InferredColumnType;
  nonNullCount: number;
  nullCount: number;
  nullPct: number;
  uniqueCount: number;
  sampleValues: string[];
  numericMin?: number;
  numericMax?: number;
  numericMean?: number;
  numericMedian?: number;
  modeValue?: string;
  topCategories?: string[];
  correlationWithTarget?: number;
  warnings: string[];
}

export interface TargetSuggestion {
  column: string;
  task: TaskType;
  score: number;
  reasons: string[];
}

export interface DatasetProfile {
  domain: string;
  suggestedTitle: string;
  rowCount: number;
  colCount: number;
  columns: ColumnProfile[];
  targetSuggestions: TargetSuggestion[];
  selectedTarget: string;
  task: TaskType;
  timeColumn: string | null;
  droppedColumns: string[];
  leakageWarnings: string[];
  imbalanceWarning: string | null;
  globalWarnings: string[];
}

export interface PrepareConfig {
  capOutliers: boolean;
  addMissingFlags: boolean;
  useTimeSplit: boolean;
  testFraction: number;
  seed: number;
}

export interface FittedFeatureEncoder {
  column: string;
  kind: 'numeric' | 'boolean' | 'date' | 'onehot' | 'freq_target';
  median?: number;
  iqrLow?: number;
  iqrHigh?: number;
  mean?: number;
  std?: number;
  addMissingFlag?: boolean;
  categories?: string[];
  freqMap?: Record<string, number>;
  targetMeanMap?: Record<string, number>;
  globalTargetMean?: number;
  modeCategory?: string;
  outputFeatures: string[];
}

export interface PreparedSplit {
  XTrain: number[][];
  yTrain: number[];
  XTest: number[][];
  yTest: number[];
  featureNames: string[];
  classLabels?: string[];
  splitKind: 'time-ordered' | 'stratified-random' | 'random';
  splitNote: string;
  encoders: FittedFeatureEncoder[];
  rawFeatureDefaults: Record<string, string | number>;
  rawFeatureRanges: Record<
    string,
    {
      kind: 'numeric' | 'categorical' | 'boolean' | 'date';
      min?: number;
      max?: number;
      median?: number;
      options?: string[];
      defaultValue: string | number;
    }
  >;
  summary: {
    rowsBefore: number;
    rowsAfter: number;
    duplicatesRemoved: number;
    missingTargetRowsDropped: number;
    droppedColumns: string[];
    outliersCappedCount: number;
    missingFlagsAdded: string[];
    encodedFeatureCount: number;
    stepsPlainEnglish: string[];
  };
}

export type ModelKey =
  | 'ridge'
  | 'linear'
  | 'random_forest'
  | 'gradient_boosting'
  | 'knn'
  | 'logistic_regression';

export interface TrainedModelEntry {
  key: ModelKey;
  name: string;
  task: TaskType;
  cvScoreMean: number;
  cvScoreStd: number;
  testMetrics: {
    // Regression
    r2?: number;
    mae?: number;
    rmse?: number;
    baselineMae?: number;
    baselineRmse?: number;
    // Classification
    accuracy?: number;
    f1?: number;
    rocAuc?: number;
    baselineAccuracy?: number;
  };
  residualQuantile10?: number;
  residualQuantile90?: number;
  featureImportance: { feature: string; importance: number }[];
  testPredictions: number[];
  confusionMatrix?: number[][];
  trainTimeMs: number;
  serialized: SerializedModelPayload;
}

export interface SerializedModelPayload {
  version: string;
  key: ModelKey;
  name: string;
  task: TaskType;
  featureNames: string[];
  classLabels?: string[];
  residualQuantile10?: number;
  residualQuantile90?: number;
  artifact: unknown;
}

export interface TrainingRunResult {
  task: TaskType;
  targetColumn: string;
  datasetTitle: string;
  bestModelKey: ModelKey;
  models: TrainedModelEntry[];
  yTest: number[];
  honestWarnings: string[];
  preparedSummary: PreparedSplit['summary'];
  encoders: FittedFeatureEncoder[];
  rawFeatureRanges: PreparedSplit['rawFeatureRanges'];
  classLabels?: string[];
  totalTimeMs: number;
}

export interface PersistedWorkspaceState {
  step: StepId;
  rawDataset: RawDataset | null;
  profile: DatasetProfile | null;
  prepareConfig: PrepareConfig;
  trainingResult: TrainingRunResult | null;
  updatedAt: number;
}
