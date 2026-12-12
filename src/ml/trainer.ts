import type {
  DatasetProfile,
  ModelKey,
  PreparedSplit,
  TrainedModelEntry,
  TrainingRunResult,
} from '../types';
import { seededShuffle } from '../utils/rng';
import {
  computeAccuracy,
  computeConfusionMatrix,
  computeMacroF1,
  computeMae,
  computeNaiveClassificationBaseline,
  computeNaiveRegressionBaseline,
  computeR2,
  computeResidualQuantiles,
  computeRmse,
  computeRocAuc,
} from './metrics';
import { trainModelByKey } from './models';

export interface TrainProgress {
  pct: number;
  message: string;
}

const REGRESSION_CANDIDATES: { key: ModelKey; name: string }[] = [
  { key: 'linear', name: 'Linear Regression' },
  { key: 'ridge', name: 'Ridge Regression' },
  { key: 'random_forest', name: 'Random Forest' },
  { key: 'gradient_boosting', name: 'Gradient Boosting' },
  { key: 'knn', name: 'k-NN Regressor' },
];

const CLASSIFICATION_CANDIDATES: { key: ModelKey; name: string }[] = [
  { key: 'logistic_regression', name: 'Logistic Regression' },
  { key: 'random_forest', name: 'Random Forest Classifier' },
  { key: 'gradient_boosting', name: 'Gradient Boosting Classifier' },
  { key: 'knn', name: 'k-NN Classifier' },
];

function computeKFoldCv(
  key: ModelKey,
  X: number[][],
  y: number[],
  task: 'regression' | 'classification',
  numClasses: number,
  featureNames: string[],
  seed: number,
): { mean: number; std: number } {
  const folds = Math.min(5, Math.max(2, Math.floor(X.length / 4)));
  if (X.length < 10) return { mean: 0, std: 0 };

  const indices = seededShuffle(
    Array.from({ length: X.length }, (_, i) => i),
    seed,
  );
  // Cap CV rows at 1000 for fast <10s total worker runtime on 10k-50k datasets
  const activeIdx = indices.slice(0, Math.min(1000, indices.length));
  const foldSize = Math.floor(activeIdx.length / folds);
  const scores: number[] = [];

  for (let f = 0; f < folds; f++) {
    const valStart = f * foldSize;
    const valEnd = f === folds - 1 ? activeIdx.length : (f + 1) * foldSize;
    const valSet = new Set(activeIdx.slice(valStart, valEnd));

    const XTr: number[][] = [];
    const yTr: number[] = [];
    const XVal: number[][] = [];
    const yVal: number[] = [];

    for (const idx of activeIdx) {
      if (valSet.has(idx)) {
        XVal.push(X[idx]);
        yVal.push(y[idx]);
      } else {
        XTr.push(X[idx]);
        yTr.push(y[idx]);
      }
    }

    const trained = trainModelByKey(key, XTr, yTr, task, numClasses, featureNames, seed + f);
    const preds = trained.predict(XVal);
    if (task === 'regression') {
      scores.push(computeR2(yVal, preds));
    } else {
      scores.push(computeAccuracy(yVal, preds));
    }
  }

  const mean = scores.reduce((a, b) => a + b, 0) / scores.length;
  const variance = scores.reduce((a, b) => a + (b - mean) ** 2, 0) / scores.length;
  return { mean, std: Math.sqrt(variance) };
}

export function trainAllModels(
  prepared: PreparedSplit,
  profile: DatasetProfile,
  seed = 42,
  onProgress?: (p: TrainProgress) => void,
  shouldCancel?: () => boolean,
): TrainingRunResult {
  const tStart = performance.now();
  const task = profile.task;
  const numClasses = prepared.classLabels?.length ?? 2;
  const candidates = task === 'regression' ? REGRESSION_CANDIDATES : CLASSIFICATION_CANDIDATES;
  const totalSteps = candidates.length;
  const models: TrainedModelEntry[] = [];

  const regBaseline =
    task === 'regression' ? computeNaiveRegressionBaseline(prepared.yTrain, prepared.yTest) : null;
  const clsBaseline =
    task === 'classification'
      ? computeNaiveClassificationBaseline(prepared.yTrain, prepared.yTest)
      : null;

  for (let i = 0; i < candidates.length; i++) {
    if (shouldCancel?.()) {
      throw new Error('CANCELLED');
    }
    const cand = candidates[i];
    onProgress?.({
      pct: Math.round((i / totalSteps) * 90) + 5,
      message: `Training ${cand.name} (5-fold CV + test evaluation)...`,
    });

    const mStart = performance.now();
    const cv = computeKFoldCv(
      cand.key,
      prepared.XTrain,
      prepared.yTrain,
      task,
      numClasses,
      prepared.featureNames,
      seed,
    );

    if (shouldCancel?.()) {
      throw new Error('CANCELLED');
    }

    const fitted = trainModelByKey(
      cand.key,
      prepared.XTrain,
      prepared.yTrain,
      task,
      numClasses,
      prepared.featureNames,
      seed,
    );
    const testPreds = fitted.predict(prepared.XTest);

    if (task === 'regression') {
      const r2 = computeR2(prepared.yTest, testPreds);
      const mae = computeMae(prepared.yTest, testPreds);
      const rmse = computeRmse(prepared.yTest, testPreds);
      const { q10, q90 } = computeResidualQuantiles(prepared.yTest, testPreds);

      models.push({
        key: cand.key,
        name: cand.name,
        task,
        cvScoreMean: cv.mean,
        cvScoreStd: cv.std,
        testMetrics: {
          r2,
          mae,
          rmse,
          baselineMae: regBaseline!.mae,
          baselineRmse: regBaseline!.rmse,
        },
        residualQuantile10: q10,
        residualQuantile90: q90,
        featureImportance: fitted.importance,
        testPredictions: testPreds,
        trainTimeMs: Math.round(performance.now() - mStart),
        serialized: {
          version: '1.0.0',
          key: cand.key,
          name: cand.name,
          task,
          featureNames: prepared.featureNames,
          residualQuantile10: q10,
          residualQuantile90: q90,
          artifact: fitted.artifact,
        },
      });
    } else {
      const probs = fitted.predictProba(prepared.XTest);
      const accuracy = computeAccuracy(prepared.yTest, testPreds);
      const f1 = computeMacroF1(prepared.yTest, testPreds, numClasses);
      const rocAuc = computeRocAuc(prepared.yTest, probs, numClasses);
      const cm = computeConfusionMatrix(prepared.yTest, testPreds, numClasses);

      models.push({
        key: cand.key,
        name: cand.name,
        task,
        cvScoreMean: cv.mean,
        cvScoreStd: cv.std,
        testMetrics: {
          accuracy,
          f1,
          rocAuc,
          baselineAccuracy: clsBaseline!,
        },
        featureImportance: fitted.importance,
        testPredictions: testPreds,
        confusionMatrix: cm,
        trainTimeMs: Math.round(performance.now() - mStart),
        serialized: {
          version: '1.0.0',
          key: cand.key,
          name: cand.name,
          task,
          featureNames: prepared.featureNames,
          classLabels: prepared.classLabels,
          artifact: fitted.artifact,
        },
      });
    }
  }

  // Sort models by CV score descending (tie-break by test metric)
  models.sort((a, b) => {
    const diff = b.cvScoreMean - a.cvScoreMean;
    if (Math.abs(diff) > 1e-4) return diff;
    if (task === 'regression') return (b.testMetrics.r2 ?? 0) - (a.testMetrics.r2 ?? 0);
    return (b.testMetrics.f1 ?? 0) - (a.testMetrics.f1 ?? 0);
  });

  const best = models[0];
  const honestWarnings: string[] = [];

  if (prepared.summary.rowsAfter < 40) {
    honestWarnings.push(
      `Tiny dataset (${prepared.summary.rowsAfter} rows) — test scores may vary widely on new data.`,
    );
  }

  if (task === 'regression') {
    const r2 = best.testMetrics.r2 ?? 0;
    const mae = best.testMetrics.mae ?? 0;
    const baseMae = best.testMetrics.baselineMae ?? mae;
    if (r2 < 0.3) {
      honestWarnings.push(
        `Weak signal: best model R² is ${r2.toFixed(3)} (< 0.30). The input features only weakly explain "${profile.selectedTarget}".`,
      );
    }
    if (baseMae > 0 && mae >= baseMae * 0.95) {
      honestWarnings.push(
        `Model MAE (${mae.toFixed(2)}) barely beats the naive mean baseline (${baseMae.toFixed(2)}).`,
      );
    }
  } else {
    const acc = best.testMetrics.accuracy ?? 0;
    const baseAcc = best.testMetrics.baselineAccuracy ?? 0;
    if (acc <= baseAcc + 0.02) {
      honestWarnings.push(
        `Best accuracy (${(acc * 100).toFixed(1)}%) barely beats predicting the majority class (${(baseAcc * 100).toFixed(1)}%).`,
      );
    }
  }

  onProgress?.({ pct: 100, message: `Complete — Best model: ${best.name}` });

  return {
    task,
    targetColumn: profile.selectedTarget,
    datasetTitle: profile.suggestedTitle,
    bestModelKey: best.key,
    models,
    yTest: prepared.yTest,
    honestWarnings,
    preparedSummary: prepared.summary,
    encoders: prepared.encoders,
    rawFeatureRanges: prepared.rawFeatureRanges,
    classLabels: prepared.classLabels,
    totalTimeMs: Math.round(performance.now() - tStart),
  };
}
