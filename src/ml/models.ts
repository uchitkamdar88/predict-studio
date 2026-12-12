import { Matrix, solve } from 'ml-matrix';
import { RandomForestClassifier, RandomForestRegression } from 'ml-random-forest';
import type { ModelKey, SerializedModelPayload, TaskType } from '../types';
import { createRng } from '../utils/rng';

// ─────────────────────────────────────────────────────────────────────────────
// Ridge / Linear Regression (closed-form via ml-matrix)
// ─────────────────────────────────────────────────────────────────────────────
export interface LinearArtifact {
  weights: number[];
  bias: number;
}

export function trainLinearOrRidge(
  X: number[][],
  y: number[],
  alpha: number,
  featureNames: string[],
): {
  artifact: LinearArtifact;
  predict: (rows: number[][]) => number[];
  importance: { feature: string; importance: number }[];
} {
  const n = X.length;
  const d = X[0]?.length ?? 0;
  if (n === 0 || d === 0) {
    return {
      artifact: { weights: [], bias: 0 },
      predict: (rows) => rows.map(() => 0),
      importance: [],
    };
  }

  // Augment X with bias column of 1s (regularize only feature weights, not bias)
  const Xb = new Matrix(n, d + 1);
  for (let i = 0; i < n; i++) {
    Xb.set(i, 0, 1);
    for (let j = 0; j < d; j++) {
      Xb.set(i, j + 1, X[i][j]);
    }
  }
  const yVec = Matrix.columnVector(y);
  const Xt = Xb.transpose();
  const XtX = Xt.mmul(Xb);
  for (let j = 1; j <= d; j++) {
    XtX.set(j, j, XtX.get(j, j) + alpha);
  }
  XtX.set(0, 0, XtX.get(0, 0) + 1e-9);

  const Xty = Xt.mmul(yVec);
  const sol = solve(XtX, Xty);
  const bias = sol.get(0, 0);
  const weights = Array.from({ length: d }, (_, j) => sol.get(j + 1, 0));

  const predict = (rows: number[][]) =>
    rows.map((row) => {
      let acc = bias;
      for (let j = 0; j < d; j++) acc += weights[j] * (row[j] ?? 0);
      return acc;
    });

  const absSum = weights.reduce((a, w) => a + Math.abs(w), 0) || 1;
  const importance = featureNames
    .map((f, j) => ({ feature: f, importance: Math.abs(weights[j] ?? 0) / absSum }))
    .sort((a, b) => b.importance - a.importance);

  return { artifact: { weights, bias }, predict, importance };
}

// ─────────────────────────────────────────────────────────────────────────────
// Fast TypeScript Gradient Boosted Trees (Regression & Classification)
// ─────────────────────────────────────────────────────────────────────────────
interface GbtNode {
  leafValue?: number;
  featureIdx?: number;
  threshold?: number;
  left?: GbtNode;
  right?: GbtNode;
}

interface GbtArtifact {
  initScore: number;
  learningRate: number;
  trees: GbtNode[][]; // [classIndex][treeIndex] (classIndex=0 for regression/binary)
  numClasses: number;
}

function fitRegressionTree(
  X: number[][],
  residuals: number[],
  indices: number[],
  depth: number,
  maxDepth: number,
  minSamplesLeaf: number,
  featureGain: number[],
): GbtNode {
  const n = indices.length;
  let sum = 0;
  for (let i = 0; i < n; i++) sum += residuals[indices[i]];
  const mean = n > 0 ? sum / n : 0;

  if (depth >= maxDepth || n < minSamplesLeaf * 2) {
    return { leafValue: mean };
  }

  const d = X[0]?.length ?? 0;
  let bestGain = 1e-9;
  let bestFeat = -1;
  let bestThresh = 0;
  let bestLeft: number[] = [];
  let bestRight: number[] = [];

  const totalScore = (sum * sum) / n;

  for (let f = 0; f < d; f++) {
    // Sample up to 24 threshold quantiles for fast O(n) scanning
    const vals: number[] = new Array(n);
    for (let i = 0; i < n; i++) vals[i] = X[indices[i]][f];
    vals.sort((a, b) => a - b);
    if (vals[0] === vals[n - 1]) continue;

    const bins = Math.min(12, n - 1);
    const seenThresh = new Set<number>();

    for (let b = 1; b <= bins; b++) {
      const thresh = vals[Math.floor((b * (n - 1)) / (bins + 1))];
      if (seenThresh.has(thresh)) continue;
      seenThresh.add(thresh);

      let leftSum = 0;
      let leftCount = 0;
      for (let i = 0; i < n; i++) {
        const idx = indices[i];
        if (X[idx][f] <= thresh) {
          leftSum += residuals[idx];
          leftCount++;
        }
      }
      const rightCount = n - leftCount;
      if (leftCount < minSamplesLeaf || rightCount < minSamplesLeaf) continue;

      const rightSum = sum - leftSum;
      const gain = (leftSum * leftSum) / leftCount + (rightSum * rightSum) / rightCount - totalScore;
      if (gain > bestGain) {
        bestGain = gain;
        bestFeat = f;
        bestThresh = thresh;
      }
    }
  }

  if (bestFeat === -1) {
    return { leafValue: mean };
  }

  featureGain[bestFeat] += bestGain;
  bestLeft = [];
  bestRight = [];
  for (let i = 0; i < n; i++) {
    const idx = indices[i];
    if (X[idx][bestFeat] <= bestThresh) bestLeft.push(idx);
    else bestRight.push(idx);
  }

  return {
    featureIdx: bestFeat,
    threshold: bestThresh,
    left: fitRegressionTree(X, residuals, bestLeft, depth + 1, maxDepth, minSamplesLeaf, featureGain),
    right: fitRegressionTree(X, residuals, bestRight, depth + 1, maxDepth, minSamplesLeaf, featureGain),
  };
}

function predictGbtTree(node: GbtNode, row: number[]): number {
  let curr = node;
  while (curr.leafValue === undefined) {
    const val = row[curr.featureIdx!] ?? 0;
    curr = val <= curr.threshold! ? curr.left! : curr.right!;
  }
  return curr.leafValue;
}

export function trainGradientBoosting(
  X: number[][],
  y: number[],
  task: TaskType,
  numClasses: number,
  featureNames: string[],
  seed = 42,
): {
  artifact: GbtArtifact;
  predict: (rows: number[][]) => number[];
  predictProba: (rows: number[][]) => number[][];
  importance: { feature: string; importance: number }[];
} {
  const n = X.length;
  const d = X[0]?.length ?? 0;
  const featureGain = new Array(d).fill(0);
  const learningRate = 0.14;
  const nEstimators = n > 3000 ? 30 : 45;
  const maxDepth = 3;
  const minLeaf = Math.max(2, Math.floor(n * 0.005));
  const rng = createRng(seed);

  // Subsample rows per tree for regularization & speed
  const sampleSize = Math.max(4, Math.min(2500, Math.floor(n * 0.8)));

  if (task === 'regression') {
    const initScore = y.reduce((a, b) => a + b, 0) / Math.max(1, n);
    const preds = new Array(n).fill(initScore);
    const trees: GbtNode[] = [];

    for (let m = 0; m < nEstimators; m++) {
      const residuals = y.map((yi, i) => yi - preds[i]);
      const indices: number[] = [];
      for (let i = 0; i < sampleSize; i++) {
        indices.push(Math.floor(rng() * n));
      }
      const tree = fitRegressionTree(X, residuals, indices, 0, maxDepth, minLeaf, featureGain);
      trees.push(tree);
      for (let i = 0; i < n; i++) {
        preds[i] += learningRate * predictGbtTree(tree, X[i]);
      }
    }

    const artifact: GbtArtifact = { initScore, learningRate, trees: [trees], numClasses: 1 };
    const predict = (rows: number[][]) =>
      rows.map((r) => {
        let s = initScore;
        for (const t of trees) s += learningRate * predictGbtTree(t, r);
        return s;
      });
    const totalGain = featureGain.reduce((a, b) => a + b, 0) || 1;
    const importance = featureNames
      .map((f, j) => ({ feature: f, importance: featureGain[j] / totalGain }))
      .sort((a, b) => b.importance - a.importance);

    return {
      artifact,
      predict,
      predictProba: (rows) => rows.map(() => [1]),
      importance,
    };
  }

  // Classification: One-vs-Rest log-odds trees
  const effectiveClasses = Math.max(2, numClasses);
  const classTrees: GbtNode[][] = [];
  const initScore = 0;

  for (let c = 0; c < effectiveClasses; c++) {
    const yBin = y.map((yi) => (yi === c ? 1 : 0));
    const scores = new Array(n).fill(0);
    const treesForClass: GbtNode[] = [];

    for (let m = 0; m < Math.min(35, nEstimators); m++) {
      const residuals = yBin.map((yb, i) => {
        const p = 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, scores[i]))));
        return yb - p;
      });
      const indices: number[] = [];
      for (let i = 0; i < sampleSize; i++) indices.push(Math.floor(rng() * n));
      const tree = fitRegressionTree(X, residuals, indices, 0, maxDepth, minLeaf, featureGain);
      treesForClass.push(tree);
      for (let i = 0; i < n; i++) {
        scores[i] += learningRate * 2 * predictGbtTree(tree, X[i]);
      }
    }
    classTrees.push(treesForClass);
  }

  const artifact: GbtArtifact = {
    initScore,
    learningRate: learningRate * 2,
    trees: classTrees,
    numClasses: effectiveClasses,
  };

  const predictProba = (rows: number[][]) =>
    rows.map((r) => {
      const logits = classTrees.map((treesForC) => {
        let s = 0;
        for (const t of treesForC) s += artifact.learningRate * predictGbtTree(t, r);
        return s;
      });
      const maxL = Math.max(...logits);
      const exps = logits.map((l) => Math.exp(Math.max(-30, l - maxL)));
      const sumE = exps.reduce((a, b) => a + b, 0) || 1;
      return exps.map((e) => e / sumE);
    });

  const predict = (rows: number[][]) =>
    predictProba(rows).map((probs) => {
      let best = 0;
      for (let c = 1; c < probs.length; c++) if (probs[c] > probs[best]) best = c;
      return best;
    });

  const totalGain = featureGain.reduce((a, b) => a + b, 0) || 1;
  const importance = featureNames
    .map((f, j) => ({ feature: f, importance: featureGain[j] / totalGain }))
    .sort((a, b) => b.importance - a.importance);

  return { artifact, predict, predictProba, importance };
}

// ─────────────────────────────────────────────────────────────────────────────
// k-Nearest Neighbors (capped seeded reference index for <50ms inference)
// ─────────────────────────────────────────────────────────────────────────────
interface KnnArtifact {
  k: number;
  task: TaskType;
  numClasses: number;
  XRef: number[][];
  yRef: number[];
}

export function trainKnn(
  X: number[][],
  y: number[],
  task: TaskType,
  numClasses: number,
  featureNames: string[],
  seed = 42,
): {
  artifact: KnnArtifact;
  predict: (rows: number[][]) => number[];
  predictProba: (rows: number[][]) => number[][];
  importance: { feature: string; importance: number }[];
} {
  const maxRef = 600;
  const rng = createRng(seed);
  let XRef = X;
  let yRef = y;
  if (X.length > maxRef) {
    const idxs: number[] = [];
    for (let i = 0; i < maxRef; i++) idxs.push(Math.floor(rng() * X.length));
    XRef = idxs.map((idx) => X[idx]);
    yRef = idxs.map((idx) => y[idx]);
  }
  const k = Math.min(7, Math.max(1, XRef.length));
  const artifact: KnnArtifact = { k, task, numClasses, XRef, yRef };

  const scoreRow = (row: number[]) => {
    const dists: { d: number; y: number }[] = new Array(XRef.length);
    for (let i = 0; i < XRef.length; i++) {
      let sq = 0;
      const ref = XRef[i];
      for (let j = 0; j < row.length; j++) {
        const diff = (row[j] ?? 0) - (ref[j] ?? 0);
        sq += diff * diff;
      }
      dists[i] = { d: sq, y: yRef[i] };
    }
    dists.sort((a, b) => a.d - b.d);
    return dists.slice(0, k);
  };

  const predictProba = (rows: number[][]) =>
    rows.map((row) => {
      const neighbors = scoreRow(row);
      const probs = new Array(Math.max(2, numClasses)).fill(0);
      for (const nb of neighbors) {
        const c = Math.max(0, Math.min(probs.length - 1, nb.y));
        probs[c] += 1 / neighbors.length;
      }
      return probs;
    });

  const predict = (rows: number[][]) => {
    if (task === 'regression') {
      return rows.map((row) => {
        const neighbors = scoreRow(row);
        let wSum = 0;
        let valSum = 0;
        for (const nb of neighbors) {
          const w = 1 / (Math.sqrt(nb.d) + 1e-4);
          wSum += w;
          valSum += w * nb.y;
        }
        return wSum > 0 ? valSum / wSum : 0;
      });
    }
    return predictProba(rows).map((probs) => {
      let best = 0;
      for (let c = 1; c < probs.length; c++) if (probs[c] > probs[best]) best = c;
      return best;
    });
  };

  const uniform = 1 / Math.max(1, featureNames.length);
  return {
    artifact,
    predict,
    predictProba,
    importance: featureNames.map((f) => ({ feature: f, importance: uniform })),
  };
}

// ─────────────────────────────────────────────────────────────────────────────
// Logistic Regression (Multiclass Softmax with L2 Regularization)
// ─────────────────────────────────────────────────────────────────────────────
interface LogisticArtifact {
  numClasses: number;
  weights: number[][]; // [class][feature]
  biases: number[];
}

export function trainLogisticRegression(
  X: number[][],
  y: number[],
  numClasses: number,
  featureNames: string[],
): {
  artifact: LogisticArtifact;
  predict: (rows: number[][]) => number[];
  predictProba: (rows: number[][]) => number[][];
  importance: { feature: string; importance: number }[];
} {
  const n = X.length;
  const d = X[0]?.length ?? 0;
  const C = Math.max(2, numClasses);
  const weights = Array.from({ length: C }, () => new Array(d).fill(0));
  const biases = new Array(C).fill(0);

  const epochs = 160;
  const lr = 0.25;
  const l2 = 0.01;

  for (let epoch = 0; epoch < epochs; epoch++) {
    const gradW = Array.from({ length: C }, () => new Array(d).fill(0));
    const gradB = new Array(C).fill(0);

    for (let i = 0; i < n; i++) {
      const row = X[i];
      const logits = new Array(C);
      for (let c = 0; c < C; c++) {
        let z = biases[c];
        for (let j = 0; j < d; j++) z += weights[c][j] * row[j];
        logits[c] = z;
      }
      const maxL = Math.max(...logits);
      const exps = logits.map((l) => Math.exp(Math.max(-30, l - maxL)));
      const sumE = exps.reduce((a, b) => a + b, 0) || 1;
      const target = y[i];

      for (let c = 0; c < C; c++) {
        const err = exps[c] / sumE - (c === target ? 1 : 0);
        gradB[c] += err;
        for (let j = 0; j < d; j++) {
          gradW[c][j] += err * row[j];
        }
      }
    }

    for (let c = 0; c < C; c++) {
      biases[c] -= (lr * gradB[c]) / Math.max(1, n);
      for (let j = 0; j < d; j++) {
        weights[c][j] -= lr * (gradW[c][j] / Math.max(1, n) + l2 * weights[c][j]);
      }
    }
  }

  const artifact: LogisticArtifact = { numClasses: C, weights, biases };

  const predictProba = (rows: number[][]) =>
    rows.map((row) => {
      const logits = new Array(C);
      for (let c = 0; c < C; c++) {
        let z = biases[c];
        for (let j = 0; j < d; j++) z += weights[c][j] * (row[j] ?? 0);
        logits[c] = z;
      }
      const maxL = Math.max(...logits);
      const exps = logits.map((l) => Math.exp(Math.max(-30, l - maxL)));
      const sumE = exps.reduce((a, b) => a + b, 0) || 1;
      return exps.map((e) => e / sumE);
    });

  const predict = (rows: number[][]) =>
    predictProba(rows).map((probs) => {
      let best = 0;
      for (let c = 1; c < probs.length; c++) if (probs[c] > probs[best]) best = c;
      return best;
    });

  const featScores = featureNames.map((f, j) => {
    let s = 0;
    for (let c = 0; c < C; c++) s += Math.abs(weights[c][j] ?? 0);
    return { feature: f, raw: s };
  });
  const total = featScores.reduce((a, b) => a + b.raw, 0) || 1;
  const importance = featScores
    .map((x) => ({ feature: x.feature, importance: x.raw / total }))
    .sort((a, b) => b.importance - a.importance);

  return { artifact, predict, predictProba, importance };
}

// ─────────────────────────────────────────────────────────────────────────────
// Random Forest Wrapper (ml-random-forest) + Permutation-lite Importance
// ─────────────────────────────────────────────────────────────────────────────
export function trainRandomForestModel(
  X: number[][],
  y: number[],
  task: TaskType,
  numClasses: number,
  featureNames: string[],
  seed = 42,
): {
  artifact: unknown;
  predict: (rows: number[][]) => number[];
  predictProba: (rows: number[][]) => number[][];
  importance: { feature: string; importance: number }[];
} {
  const nEstimators = X.length > 3000 ? 14 : 25;
  const maxSamples = Math.min(1.0, Math.max(0.3, 2500 / Math.max(1, X.length)));
  const d = X[0]?.length ?? 1;
  const maxFeatures = d <= 4 ? d : 0.75;

  if (task === 'regression') {
    const rf = new RandomForestRegression({
      seed,
      nEstimators,
      maxFeatures,
      replacement: false,
      useSampleBagging: true,
      noOOB: true,
      treeOptions: { maxDepth: 10, minNumSamples: 3 },
    } as any);
    let XFit = X;
    let yFit = y;
    if (X.length > 2500) {
      const rng = createRng(seed);
      const step = maxSamples;
      const subX: number[][] = [];
      const subY: number[] = [];
      for (let i = 0; i < X.length; i++) {
        if (rng() <= step) {
          subX.push(X[i]);
          subY.push(y[i]);
        }
      }
      if (subX.length > 100) {
        XFit = subX;
        yFit = subY;
      }
    }
    rf.train(XFit, yFit);

    const predict = (rows: number[][]) => rf.predict(rows);

    // Quick variance-based permutation importance on a 150-row slice
    const sliceN = Math.min(150, XFit.length);
    const baseSlice = XFit.slice(0, sliceN);
    const ySlice = yFit.slice(0, sliceN);
    const basePred = rf.predict(baseSlice);
    const baseErr = ySlice.reduce((acc, yi, i) => acc + (yi - basePred[i]) ** 2, 0);

    const impRaw = featureNames.map((f, colIdx) => {
      const perturbed = baseSlice.map((r, i) => {
        const copy = [...r];
        copy[colIdx] = baseSlice[(i + 17) % sliceN][colIdx];
        return copy;
      });
      const pPred = rf.predict(perturbed);
      const pErr = ySlice.reduce((acc, yi, i) => acc + (yi - pPred[i]) ** 2, 0);
      return { feature: f, raw: Math.max(0, pErr - baseErr) };
    });
    const tot = impRaw.reduce((a, b) => a + b.raw, 0) || 1;
    const importance = impRaw
      .map((x) => ({ feature: x.feature, importance: x.raw / tot }))
      .sort((a, b) => b.importance - a.importance);

    return {
      artifact: rf.toJSON(),
      predict,
      predictProba: (rows) => rows.map(() => [1]),
      importance,
    };
  }

  const rfCls = new RandomForestClassifier({
    seed,
    nEstimators,
    maxFeatures,
    replacement: false,
    useSampleBagging: true,
    noOOB: true,
    treeOptions: { maxDepth: 14, minNumSamples: 2 },
  } as any);
  rfCls.train(X, y);

  const predict = (rows: number[][]) => rfCls.predict(rows);
  const predictProba = (rows: number[][]) => {
    const C = Math.max(2, numClasses);
    const preds = rfCls.predict(rows);
    return preds.map((p) => {
      const vec = new Array(C).fill(0.05 / Math.max(1, C - 1));
      const idx = Math.max(0, Math.min(C - 1, p));
      vec[idx] = 0.95;
      return vec;
    });
  };

  const sliceN = Math.min(150, X.length);
  const baseSlice = X.slice(0, sliceN);
  const ySlice = y.slice(0, sliceN);
  const basePred = rfCls.predict(baseSlice);
  const baseAcc = ySlice.filter((yi, i) => yi === basePred[i]).length;

  const impRaw = featureNames.map((f, colIdx) => {
    const perturbed = baseSlice.map((r, i) => {
      const copy = [...r];
      copy[colIdx] = baseSlice[(i + 17) % sliceN][colIdx];
      return copy;
    });
    const pPred = rfCls.predict(perturbed);
    const pAcc = ySlice.filter((yi, i) => yi === pPred[i]).length;
    return { feature: f, raw: Math.max(0, baseAcc - pAcc) };
  });
  const tot = impRaw.reduce((a, b) => a + b.raw, 0) || 1;
  const importance = impRaw
    .map((x) => ({ feature: x.feature, importance: x.raw / tot }))
    .sort((a, b) => b.importance - a.importance);

  return {
    artifact: rfCls.toJSON(),
    predict,
    predictProba,
    importance,
  };
}

// ─────────────────────────────────────────────────────────────────────────────
// Unified Dispatch & Serialized Model Inference (JSON Export/Import)
// ─────────────────────────────────────────────────────────────────────────────
export function trainModelByKey(
  key: ModelKey,
  X: number[][],
  y: number[],
  task: TaskType,
  numClasses: number,
  featureNames: string[],
  seed = 42,
): {
  artifact: unknown;
  predict: (rows: number[][]) => number[];
  predictProba: (rows: number[][]) => number[][];
  importance: { feature: string; importance: number }[];
} {
  if (key === 'linear') {
    const res = trainLinearOrRidge(X, y, 1e-6, featureNames);
    return { ...res, predictProba: (rows) => rows.map(() => [1]) };
  }
  if (key === 'ridge') {
    const res = trainLinearOrRidge(X, y, 1.0, featureNames);
    return { ...res, predictProba: (rows) => rows.map(() => [1]) };
  }
  if (key === 'random_forest') {
    return trainRandomForestModel(X, y, task, numClasses, featureNames, seed);
  }
  if (key === 'gradient_boosting') {
    return trainGradientBoosting(X, y, task, numClasses, featureNames, seed);
  }
  if (key === 'knn') {
    return trainKnn(X, y, task, numClasses, featureNames, seed);
  }
  if (key === 'logistic_regression') {
    return trainLogisticRegression(X, y, numClasses, featureNames);
  }
  throw new Error(`Unsupported model key: ${key}`);
}

export function predictWithSerializedModel(
  payload: SerializedModelPayload,
  rows: number[][],
): { predictions: number[]; probabilities?: number[][] } {
  const { key, task, artifact } = payload;

  if (key === 'linear' || key === 'ridge') {
    const { weights, bias } = artifact as LinearArtifact;
    const predictions = rows.map((row) => {
      let acc = bias;
      for (let j = 0; j < weights.length; j++) acc += weights[j] * (row[j] ?? 0);
      return acc;
    });
    return { predictions };
  }

  if (key === 'random_forest') {
    if (task === 'regression') {
      const rf = RandomForestRegression.load(artifact as any);
      return { predictions: rf.predict(rows) };
    }
    const rfCls = RandomForestClassifier.load(artifact as any);
    return { predictions: rfCls.predict(rows) };
  }

  if (key === 'gradient_boosting') {
    const gbt = artifact as GbtArtifact;
    if (task === 'regression') {
      const trees = gbt.trees[0] ?? [];
      const predictions = rows.map((r) => {
        let s = gbt.initScore;
        for (const t of trees) s += gbt.learningRate * predictGbtTree(t, r);
        return s;
      });
      return { predictions };
    }
    const probabilities = rows.map((r) => {
      const logits = gbt.trees.map((treesForC) => {
        let s = 0;
        for (const t of treesForC) s += gbt.learningRate * predictGbtTree(t, r);
        return s;
      });
      const maxL = Math.max(...logits);
      const exps = logits.map((l) => Math.exp(Math.max(-30, l - maxL)));
      const sumE = exps.reduce((a, b) => a + b, 0) || 1;
      return exps.map((e) => e / sumE);
    });
    const predictions = probabilities.map((probs) => {
      let best = 0;
      for (let c = 1; c < probs.length; c++) if (probs[c] > probs[best]) best = c;
      return best;
    });
    return { predictions, probabilities };
  }

  if (key === 'knn') {
    const knn = artifact as KnnArtifact;
    const predictions = rows.map((row) => {
      const dists = knn.XRef.map((ref, idx) => {
        let sq = 0;
        for (let j = 0; j < row.length; j++) {
          const diff = (row[j] ?? 0) - (ref[j] ?? 0);
          sq += diff * diff;
        }
        return { d: sq, y: knn.yRef[idx] };
      })
        .sort((a, b) => a.d - b.d)
        .slice(0, knn.k);

      if (knn.task === 'regression') {
        let wSum = 0;
        let valSum = 0;
        for (const nb of dists) {
          const w = 1 / (Math.sqrt(nb.d) + 1e-4);
          wSum += w;
          valSum += w * nb.y;
        }
        return wSum > 0 ? valSum / wSum : 0;
      }

      const votes = new Array(Math.max(2, knn.numClasses)).fill(0);
      for (const nb of dists) votes[Math.max(0, Math.min(votes.length - 1, nb.y))]++;
      let best = 0;
      for (let c = 1; c < votes.length; c++) if (votes[c] > votes[best]) best = c;
      return best;
    });
    return { predictions };
  }

  if (key === 'logistic_regression') {
    const logi = artifact as LogisticArtifact;
    const probabilities = rows.map((row) => {
      const logits = new Array(logi.numClasses);
      for (let c = 0; c < logi.numClasses; c++) {
        let z = logi.biases[c];
        for (let j = 0; j < logi.weights[c].length; j++) z += logi.weights[c][j] * (row[j] ?? 0);
        logits[c] = z;
      }
      const maxL = Math.max(...logits);
      const exps = logits.map((l) => Math.exp(Math.max(-30, l - maxL)));
      const sumE = exps.reduce((a, b) => a + b, 0) || 1;
      return exps.map((e) => e / sumE);
    });
    const predictions = probabilities.map((probs) => {
      let best = 0;
      for (let c = 1; c < probs.length; c++) if (probs[c] > probs[best]) best = c;
      return best;
    });
    return { predictions, probabilities };
  }

  throw new Error(`Unknown model key: ${String(key)}`);
}
