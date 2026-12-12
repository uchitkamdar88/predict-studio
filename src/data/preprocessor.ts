import type {
  ColumnProfile,
  DatasetProfile,
  FittedFeatureEncoder,
  PrepareConfig,
  PreparedSplit,
  RawDataset,
} from '../types';
import { seededShuffle } from '../utils/rng';
import { isMissingValue, parseBooleanValue, parseDateTimestamp, parseNumericValue } from './profiler';

function quantile(sorted: number[], q: number): number {
  if (sorted.length === 0) return 0;
  const pos = (sorted.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  if (lo === hi) return sorted[lo];
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

function deduplicateRows(rows: Record<string, unknown>[], columns: string[]): { uniqueRows: Record<string, unknown>[]; removed: number } {
  const seen = new Set<string>();
  const uniqueRows: Record<string, unknown>[] = [];
  for (const row of rows) {
    const key = columns.map((c) => String(row[c] ?? '')).join('\u0001');
    if (!seen.has(key)) {
      seen.add(key);
      uniqueRows.push(row);
    }
  }
  return { uniqueRows, removed: rows.length - uniqueRows.length };
}

function fitFeatureEncoder(
  col: ColumnProfile,
  trainRows: Record<string, unknown>[],
  yTrain: number[],
  config: PrepareConfig,
): FittedFeatureEncoder {
  const rawVals = trainRows.map((r) => r[col.name]);
  const missingCount = rawVals.filter((v) => isMissingValue(v)).length;
  const addMissingFlag = config.addMissingFlags && trainRows.length > 0 && missingCount / trainRows.length > 0.05;

  if (col.inferredType === 'numeric' || col.inferredType === 'currency' || col.inferredType === 'percent') {
    const parsed = rawVals.map((v) => parseNumericValue(v)).filter((n): n is number => n !== null);
    const sorted = [...parsed].sort((a, b) => a - b);
    const median = sorted.length > 0 ? quantile(sorted, 0.5) : 0;
    const q1 = sorted.length > 0 ? quantile(sorted, 0.25) : median;
    const q3 = sorted.length > 0 ? quantile(sorted, 0.75) : median;
    const iqr = q3 - q1;
    const iqrLow = q1 - 1.5 * iqr;
    const iqrHigh = q3 + 1.5 * iqr;

    const imputed = rawVals.map((v) => {
      const n = parseNumericValue(v) ?? median;
      return config.capOutliers && iqr > 0 ? Math.min(iqrHigh, Math.max(iqrLow, n)) : n;
    });
    const mean = imputed.reduce((a, b) => a + b, 0) / Math.max(1, imputed.length);
    const variance = imputed.reduce((a, b) => a + (b - mean) ** 2, 0) / Math.max(1, imputed.length);
    const std = Math.sqrt(variance) || 1;

    const outputFeatures = [col.name];
    if (addMissingFlag) outputFeatures.push(`${col.name}_missing`);

    return {
      column: col.name,
      kind: 'numeric',
      median,
      iqrLow: config.capOutliers && iqr > 0 ? iqrLow : undefined,
      iqrHigh: config.capOutliers && iqr > 0 ? iqrHigh : undefined,
      mean,
      std,
      addMissingFlag,
      outputFeatures,
    };
  }

  if (col.inferredType === 'boolean') {
    let trues = 0;
    let falses = 0;
    for (const v of rawVals) {
      const b = parseBooleanValue(v);
      if (b === true) trues++;
      else if (b === false) falses++;
    }
    const modeVal = trues >= falses ? 1 : 0;
    const outputFeatures = [col.name];
    if (addMissingFlag) outputFeatures.push(`${col.name}_missing`);
    return {
      column: col.name,
      kind: 'boolean',
      median: modeVal,
      addMissingFlag,
      outputFeatures,
    };
  }

  if (col.inferredType === 'date') {
    const years: number[] = [];
    const months: number[] = [];
    const dows: number[] = [];
    for (const v of rawVals) {
      const ts = parseDateTimestamp(v, col.name);
      if (ts !== null) {
        const d = new Date(ts);
        years.push(d.getUTCFullYear());
        months.push(d.getUTCMonth() + 1);
        dows.push(d.getUTCDay());
      }
    }
    const medYear = years.length ? quantile([...years].sort((a, b) => a - b), 0.5) : 2024;
    const medMonth = months.length ? quantile([...months].sort((a, b) => a - b), 0.5) : 6;
    const medDow = dows.length ? quantile([...dows].sort((a, b) => a - b), 0.5) : 3;
    return {
      column: col.name,
      kind: 'date',
      median: medYear,
      iqrLow: medMonth,
      iqrHigh: medDow,
      addMissingFlag,
      outputFeatures: [`${col.name}_year`, `${col.name}_month`, `${col.name}_dow`],
    };
  }

  // Categorical: one-hot for <= 12 unique in train, else frequency + smoothed target encoding
  const counts = new Map<string, number>();
  const targetSums = new Map<string, number>();
  for (let i = 0; i < rawVals.length; i++) {
    const v = rawVals[i];
    if (isMissingValue(v)) continue;
    const key = String(v).trim();
    counts.set(key, (counts.get(key) ?? 0) + 1);
    targetSums.set(key, (targetSums.get(key) ?? 0) + yTrain[i]);
  }
  const sortedCats = Array.from(counts.entries()).sort((a, b) => b[1] - a[1]);
  const modeCategory = sortedCats[0]?.[0] ?? 'Unknown';

  if (sortedCats.length <= 12) {
    const categories = sortedCats.map(([k]) => k);
    const outputFeatures = categories.map((cat) => `${col.name}=${cat}`);
    if (addMissingFlag) outputFeatures.push(`${col.name}_missing`);
    return {
      column: col.name,
      kind: 'onehot',
      categories,
      modeCategory,
      addMissingFlag,
      outputFeatures,
    };
  }

  const globalTargetMean = yTrain.reduce((a, b) => a + b, 0) / Math.max(1, yTrain.length);
  const smoothing = 10;
  const freqMap: Record<string, number> = {};
  const targetMeanMap: Record<string, number> = {};
  const totalNonNull = Math.max(1, Array.from(counts.values()).reduce((a, b) => a + b, 0));

  for (const [cat, cnt] of counts.entries()) {
    freqMap[cat] = cnt / totalNonNull;
    const sumY = targetSums.get(cat) ?? 0;
    targetMeanMap[cat] = (sumY + smoothing * globalTargetMean) / (cnt + smoothing);
  }

  const outputFeatures = [`${col.name}_freq`, `${col.name}_target_enc`];
  if (addMissingFlag) outputFeatures.push(`${col.name}_missing`);
  return {
    column: col.name,
    kind: 'freq_target',
    freqMap,
    targetMeanMap,
    globalTargetMean,
    modeCategory,
    addMissingFlag,
    outputFeatures,
  };
}

export function transformRowsWithEncoders(
  rows: Record<string, unknown>[],
  encoders: FittedFeatureEncoder[],
): { matrix: number[][]; outliersCapped: number } {
  let outliersCapped = 0;
  const matrix: number[][] = rows.map((row) => {
    const vec: number[] = [];
    for (const enc of encoders) {
      const raw = row[enc.column];
      const missing = isMissingValue(raw);

      if (enc.kind === 'numeric') {
        let num = parseNumericValue(raw);
        if (num === null) num = enc.median ?? 0;
        if (enc.iqrLow !== undefined && enc.iqrHigh !== undefined) {
          if (num < enc.iqrLow) {
            num = enc.iqrLow;
            outliersCapped++;
          } else if (num > enc.iqrHigh) {
            num = enc.iqrHigh;
            outliersCapped++;
          }
        }
        const scaled = (num - (enc.mean ?? 0)) / (enc.std ?? 1);
        vec.push(scaled);
        if (enc.addMissingFlag) vec.push(missing ? 1 : 0);
      } else if (enc.kind === 'boolean') {
        const b = parseBooleanValue(raw);
        vec.push(b === null ? (enc.median ?? 0) : b ? 1 : 0);
        if (enc.addMissingFlag) vec.push(missing ? 1 : 0);
      } else if (enc.kind === 'date') {
        const ts = parseDateTimestamp(raw, enc.column);
        if (ts !== null) {
          const d = new Date(ts);
          vec.push((d.getUTCFullYear() - 2020) / 5);
          vec.push(d.getUTCMonth() + 1);
          vec.push(d.getUTCDay());
        } else {
          vec.push(((enc.median ?? 2024) - 2020) / 5);
          vec.push(enc.iqrLow ?? 6);
          vec.push(enc.iqrHigh ?? 3);
        }
      } else if (enc.kind === 'onehot') {
        const valStr = missing ? (enc.modeCategory ?? '') : String(raw).trim();
        for (const cat of enc.categories ?? []) {
          vec.push(valStr === cat ? 1 : 0);
        }
        if (enc.addMissingFlag) vec.push(missing ? 1 : 0);
      } else if (enc.kind === 'freq_target') {
        const valStr = missing ? (enc.modeCategory ?? '') : String(raw).trim();
        vec.push(enc.freqMap?.[valStr] ?? 0);
        vec.push(enc.targetMeanMap?.[valStr] ?? enc.globalTargetMean ?? 0);
        if (enc.addMissingFlag) vec.push(missing ? 1 : 0);
      }
    }
    return vec;
  });

  return { matrix, outliersCapped };
}

export function prepareDataset(
  dataset: RawDataset,
  profile: DatasetProfile,
  config: PrepareConfig,
): PreparedSplit {
  const targetCol = profile.selectedTarget;
  const rowsBefore = dataset.rows.length;

  // 1. Drop rows with missing or unparseable target
  const validTargetRows: Record<string, unknown>[] = [];
  for (const row of dataset.rows) {
    const val = row[targetCol];
    if (isMissingValue(val)) continue;
    if (profile.task === 'regression' && parseNumericValue(val) === null) continue;
    validTargetRows.push(row);
  }
  const missingTargetRowsDropped = rowsBefore - validTargetRows.length;

  if (validTargetRows.length < 4) {
    throw new Error(
      `Only ${validTargetRows.length} valid rows remain after dropping missing target values. At least 4 rows are required.`,
    );
  }

  // 2. Deduplicate
  const { uniqueRows, removed: duplicatesRemoved } = deduplicateRows(validTargetRows, dataset.columns);

  // 3. Determine active feature columns
  const droppedSet = new Set<string>([targetCol, ...profile.droppedColumns]);
  const activeCols = profile.columns.filter((c) => !droppedSet.has(c.name));
  if (activeCols.length === 0) {
    throw new Error('No usable feature columns remain after dropping IDs, constants, and empty columns.');
  }

  // 4. Split BEFORE fitting any encoder/imputer/scaler (zero leakage)
  const testFraction = Math.min(0.4, Math.max(0.1, config.testFraction));
  let trainRows: Record<string, unknown>[] = [];
  let testRows: Record<string, unknown>[] = [];
  let splitKind: PreparedSplit['splitKind'] = 'random';
  let splitNote = `Seeded ${Math.round((1 - testFraction) * 100)}/${Math.round(testFraction * 100)} random split (seed=${config.seed}) + 5-fold CV`;

  if (config.useTimeSplit && profile.timeColumn && profile.timeColumn !== targetCol) {
    const tc = profile.timeColumn;
    const withTime = uniqueRows.map((r, idx) => {
      const ts = parseDateTimestamp(r[tc], tc) ?? parseNumericValue(r[tc]) ?? idx;
      return { row: r, ts };
    });
    withTime.sort((a, b) => a.ts - b.ts);
    const splitIdx = Math.max(2, Math.min(withTime.length - 1, Math.floor(withTime.length * (1 - testFraction))));
    trainRows = withTime.slice(0, splitIdx).map((x) => x.row);
    testRows = withTime.slice(splitIdx).map((x) => x.row);
    splitKind = 'time-ordered';
    splitNote = `Time-ordered split on "${tc}" (oldest ${trainRows.length} rows train → newest ${testRows.length} rows test)`;
  } else if (profile.task === 'classification') {
    const byClass = new Map<string, Record<string, unknown>[]>();
    for (const r of uniqueRows) {
      const k = String(r[targetCol]).trim();
      const arr = byClass.get(k) ?? [];
      arr.push(r);
      byClass.set(k, arr);
    }
    for (const group of byClass.values()) {
      const shuffled = seededShuffle(group, config.seed);
      const testN = Math.max(group.length > 2 ? 1 : 0, Math.round(shuffled.length * testFraction));
      const cut = Math.max(1, shuffled.length - testN);
      trainRows.push(...shuffled.slice(0, cut));
      testRows.push(...shuffled.slice(cut));
    }
    trainRows = seededShuffle(trainRows, config.seed);
    testRows = seededShuffle(testRows, config.seed + 1);
    splitKind = 'stratified-random';
    splitNote = `Stratified ${Math.round((1 - testFraction) * 100)}/${Math.round(testFraction * 100)} split (seed=${config.seed}) + 5-fold CV`;
  } else {
    const shuffled = seededShuffle(uniqueRows, config.seed);
    const cut = Math.max(2, Math.min(shuffled.length - 1, Math.floor(shuffled.length * (1 - testFraction))));
    trainRows = shuffled.slice(0, cut);
    testRows = shuffled.slice(cut);
  }

  // Encode target
  let yTrain: number[];
  let yTest: number[];
  let classLabels: string[] | undefined;

  if (profile.task === 'classification') {
    const labelSet = Array.from(new Set(uniqueRows.map((r) => String(r[targetCol]).trim()))).sort();
    classLabels = labelSet;
    const labelMap = new Map(labelSet.map((lbl, i) => [lbl, i]));
    yTrain = trainRows.map((r) => labelMap.get(String(r[targetCol]).trim()) ?? 0);
    yTest = testRows.map((r) => labelMap.get(String(r[targetCol]).trim()) ?? 0);
  } else {
    yTrain = trainRows.map((r) => parseNumericValue(r[targetCol]) ?? 0);
    yTest = testRows.map((r) => parseNumericValue(r[targetCol]) ?? 0);
  }

  // 5. Fit encoders ONLY on trainRows
  const encoders = activeCols.map((col) => fitFeatureEncoder(col, trainRows, yTrain, config));
  const featureNames = encoders.flatMap((e) => e.outputFeatures);

  const trainTransformed = transformRowsWithEncoders(trainRows, encoders);
  const testTransformed = transformRowsWithEncoders(testRows, encoders);

  // Build defaults & ranges for Step 5 Predict form (derived strictly from trainRows)
  const rawFeatureDefaults: Record<string, string | number> = {};
  const rawFeatureRanges: PreparedSplit['rawFeatureRanges'] = {};
  for (const col of activeCols) {
    if (col.inferredType === 'numeric' || col.inferredType === 'currency' || col.inferredType === 'percent') {
      const nums = trainRows.map((r) => parseNumericValue(r[col.name])).filter((n): n is number => n !== null);
      const sorted = [...nums].sort((a, b) => a - b);
      const med = sorted.length ? quantile(sorted, 0.5) : 0;
      const min = sorted.length ? sorted[0] : 0;
      const max = sorted.length ? sorted[sorted.length - 1] : 100;
      rawFeatureDefaults[col.name] = Number(med.toFixed(2));
      rawFeatureRanges[col.name] = { kind: 'numeric', min, max, median: med, defaultValue: Number(med.toFixed(2)) };
    } else if (col.inferredType === 'boolean') {
      const def = (col.modeValue ?? 'Yes');
      rawFeatureDefaults[col.name] = def;
      rawFeatureRanges[col.name] = { kind: 'boolean', options: ['Yes', 'No'], defaultValue: def };
    } else if (col.inferredType === 'date') {
      const firstValid = trainRows.find((r) => parseDateTimestamp(r[col.name], col.name) !== null)?.[col.name];
      const ts = firstValid ? parseDateTimestamp(firstValid, col.name) : Date.UTC(2024, 5, 15);
      const iso = new Date(ts ?? Date.UTC(2024, 5, 15)).toISOString().slice(0, 10);
      rawFeatureDefaults[col.name] = iso;
      rawFeatureRanges[col.name] = { kind: 'date', defaultValue: iso };
    } else {
      const opts = Array.from(new Set(trainRows.map((r) => String(r[col.name] ?? '').trim()).filter(Boolean))).slice(0, 100);
      const def = opts[0] ?? 'Unknown';
      rawFeatureDefaults[col.name] = def;
      rawFeatureRanges[col.name] = { kind: 'categorical', options: opts, defaultValue: def };
    }
  }

  const missingFlagsAdded = encoders.filter((e) => e.addMissingFlag).map((e) => `${e.column}_missing`);
  const stepsPlainEnglish: string[] = [
    duplicatesRemoved > 0
      ? `Removed ${duplicatesRemoved.toLocaleString()} exact duplicate row(s).`
      : 'Checked for duplicate rows (none found).',
    missingTargetRowsDropped > 0
      ? `Dropped ${missingTargetRowsDropped.toLocaleString()} row(s) missing target "${targetCol}".`
      : `Verified all rows have a valid "${targetCol}" value.`,
    profile.droppedColumns.length > 0
      ? `Excluded ${profile.droppedColumns.length} non-predictive column(s): ${profile.droppedColumns.join(', ')}.`
      : 'Kept all feature columns (no IDs, constants, or empty columns).',
    `Fitted median/mode imputers${config.capOutliers ? ', IQR outlier caps,' : ''} and feature encoders strictly on the training split (${trainRows.length.toLocaleString()} rows) to prevent data leakage.`,
    missingFlagsAdded.length > 0
      ? `Added ${missingFlagsAdded.length} missingness indicator column(s) for fields >5% missing.`
      : 'No fields exceeded 5% missingness.',
    `Engineered ${featureNames.length} model-ready numeric features; ${splitNote}.`,
  ];

  return {
    XTrain: trainTransformed.matrix,
    yTrain,
    XTest: testTransformed.matrix,
    yTest,
    featureNames,
    classLabels,
    splitKind,
    splitNote,
    encoders,
    rawFeatureDefaults,
    rawFeatureRanges,
    summary: {
      rowsBefore,
      rowsAfter: uniqueRows.length,
      duplicatesRemoved,
      missingTargetRowsDropped,
      droppedColumns: profile.droppedColumns,
      outliersCappedCount: trainTransformed.outliersCapped + testTransformed.outliersCapped,
      missingFlagsAdded,
      encodedFeatureCount: featureNames.length,
      stepsPlainEnglish,
    },
  };
}
