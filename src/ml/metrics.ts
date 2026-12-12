export function computeMae(yTrue: number[], yPred: number[]): number {
  if (yTrue.length === 0) return 0;
  let sum = 0;
  for (let i = 0; i < yTrue.length; i++) {
    sum += Math.abs(yTrue[i] - yPred[i]);
  }
  return sum / yTrue.length;
}

export function computeRmse(yTrue: number[], yPred: number[]): number {
  if (yTrue.length === 0) return 0;
  let sum = 0;
  for (let i = 0; i < yTrue.length; i++) {
    const d = yTrue[i] - yPred[i];
    sum += d * d;
  }
  return Math.sqrt(sum / yTrue.length);
}

export function computeR2(yTrue: number[], yPred: number[]): number {
  if (yTrue.length === 0) return 0;
  const mean = yTrue.reduce((a, b) => a + b, 0) / yTrue.length;
  let ssRes = 0;
  let ssTot = 0;
  for (let i = 0; i < yTrue.length; i++) {
    ssRes += (yTrue[i] - yPred[i]) ** 2;
    ssTot += (yTrue[i] - mean) ** 2;
  }
  if (ssTot < 1e-12) return ssRes < 1e-12 ? 1 : 0;
  return 1 - ssRes / ssTot;
}

export function computeNaiveRegressionBaseline(yTrain: number[], yTest: number[]): { mae: number; rmse: number } {
  const trainMean = yTrain.reduce((a, b) => a + b, 0) / Math.max(1, yTrain.length);
  const baselinePreds = new Array(yTest.length).fill(trainMean);
  return {
    mae: computeMae(yTest, baselinePreds),
    rmse: computeRmse(yTest, baselinePreds),
  };
}

export function computeResidualQuantiles(yTrue: number[], yPred: number[]): { q10: number; q90: number } {
  if (yTrue.length === 0) return { q10: -1, q90: 1 };
  const residuals = yTrue.map((y, i) => y - yPred[i]).sort((a, b) => a - b);
  const idx10 = Math.max(0, Math.floor((residuals.length - 1) * 0.1));
  const idx90 = Math.min(residuals.length - 1, Math.ceil((residuals.length - 1) * 0.9));
  return { q10: residuals[idx10], q90: residuals[idx90] };
}

export function computeAccuracy(yTrue: number[], yPred: number[]): number {
  if (yTrue.length === 0) return 0;
  let correct = 0;
  for (let i = 0; i < yTrue.length; i++) {
    if (yTrue[i] === yPred[i]) correct++;
  }
  return correct / yTrue.length;
}

export function computeConfusionMatrix(yTrue: number[], yPred: number[], numClasses: number): number[][] {
  const matrix = Array.from({ length: numClasses }, () => new Array(numClasses).fill(0));
  for (let i = 0; i < yTrue.length; i++) {
    const t = Math.max(0, Math.min(numClasses - 1, yTrue[i]));
    const p = Math.max(0, Math.min(numClasses - 1, yPred[i]));
    matrix[t][p]++;
  }
  return matrix;
}

export function computeMacroF1(yTrue: number[], yPred: number[], numClasses: number): number {
  if (yTrue.length === 0 || numClasses === 0) return 0;
  const cm = computeConfusionMatrix(yTrue, yPred, numClasses);
  let sumF1 = 0;
  let validClasses = 0;

  for (let c = 0; c < numClasses; c++) {
    const tp = cm[c][c];
    let fp = 0;
    let fn = 0;
    for (let j = 0; j < numClasses; j++) {
      if (j !== c) {
        fp += cm[j][c];
        fn += cm[c][j];
      }
    }
    if (tp + fp + fn === 0) continue;
    validClasses++;
    const prec = tp + fp > 0 ? tp / (tp + fp) : 0;
    const rec = tp + fn > 0 ? tp / (tp + fn) : 0;
    sumF1 += prec + rec > 0 ? (2 * prec * rec) / (prec + rec) : 0;
  }

  return validClasses > 0 ? sumF1 / validClasses : 0;
}

function binaryAuc(yBinary: number[], scores: number[]): number {
  const pairs = yBinary.map((y, i) => ({ y, s: scores[i] })).sort((a, b) => b.s - a.s);
  const totalPos = pairs.filter((p) => p.y === 1).length;
  const totalNeg = pairs.length - totalPos;
  if (totalPos === 0 || totalNeg === 0) return 0.5;

  let tp = 0;
  let fp = 0;
  let prevTp = 0;
  let prevFp = 0;
  let area = 0;

  for (let i = 0; i < pairs.length; i++) {
    if (pairs[i].y === 1) tp++;
    else fp++;
    if (i === pairs.length - 1 || pairs[i + 1].s !== pairs[i].s) {
      area += ((fp - prevFp) * (tp + prevTp)) / 2;
      prevTp = tp;
      prevFp = fp;
    }
  }
  return area / (totalPos * totalNeg);
}

export function computeRocAuc(yTrue: number[], probsMatrix: number[][], numClasses: number): number {
  if (yTrue.length === 0 || numClasses < 2) return 0.5;
  if (numClasses === 2) {
    return binaryAuc(
      yTrue.map((y) => (y === 1 ? 1 : 0)),
      probsMatrix.map((p) => p[1] ?? 0.5),
    );
  }
  let sum = 0;
  let count = 0;
  for (let c = 0; c < numClasses; c++) {
    const bin = yTrue.map((y) => (y === c ? 1 : 0));
    if (bin.every((v) => v === 0) || bin.every((v) => v === 1)) continue;
    sum += binaryAuc(
      bin,
      probsMatrix.map((p) => p[c] ?? 0),
    );
    count++;
  }
  return count > 0 ? sum / count : 0.5;
}

export function computeNaiveClassificationBaseline(yTrain: number[], yTest: number[]): number {
  const counts = new Map<number, number>();
  for (const y of yTrain) counts.set(y, (counts.get(y) ?? 0) + 1);
  let majority = 0;
  let maxCnt = -1;
  for (const [k, cnt] of counts.entries()) {
    if (cnt > maxCnt) {
      maxCnt = cnt;
      majority = k;
    }
  }
  return computeAccuracy(yTest, new Array(yTest.length).fill(majority));
}
