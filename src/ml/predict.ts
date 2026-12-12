import { isMissingValue, parseNumericValue } from '../data/profiler';
import { transformRowsWithEncoders } from '../data/preprocessor';
import type {
  FittedFeatureEncoder,
  PreparedSplit,
  SerializedModelPayload,
  TrainedModelEntry,
  TrainingRunResult,
} from '../types';
import { predictWithSerializedModel } from './models';

export interface SinglePredictionOutput {
  value: number | string;
  rawNumeric: number;
  lowBound?: number;
  highBound?: number;
  confidence?: number;
  classProbabilities?: { label: string; prob: number }[];
  outOfRangeWarnings: string[];
  unseenCategoryWarnings: string[];
  topDrivers: { column: string; impact: number; direction: 'lifts' | 'lowers' }[];
}

export function predictSingleRecord(
  modelEntry: TrainedModelEntry | SerializedModelPayload,
  encoders: FittedFeatureEncoder[],
  rawFeatureRanges: PreparedSplit['rawFeatureRanges'],
  inputRow: Record<string, unknown>,
): SinglePredictionOutput {
  const serialized = 'serialized' in modelEntry ? modelEntry.serialized : modelEntry;
  const outOfRangeWarnings: string[] = [];
  const unseenCategoryWarnings: string[] = [];

  for (const enc of encoders) {
    const raw = inputRow[enc.column];
    const rangeInfo = rawFeatureRanges[enc.column];
    if (enc.kind === 'numeric' && rangeInfo?.kind === 'numeric') {
      const num = parseNumericValue(raw);
      if (num !== null && rangeInfo.min !== undefined && rangeInfo.max !== undefined) {
        if (num < rangeInfo.min || num > rangeInfo.max) {
          outOfRangeWarnings.push(
            `"${enc.column}" (${num}) is outside training bounds [${rangeInfo.min.toLocaleString()} – ${rangeInfo.max.toLocaleString()}]; tree models cannot extrapolate beyond observed range.`,
          );
        }
      }
    } else if ((enc.kind === 'onehot' || enc.kind === 'freq_target') && !isMissingValue(raw)) {
      const str = String(raw).trim();
      const known =
        enc.kind === 'onehot'
          ? enc.categories ?? []
          : Object.keys(enc.freqMap ?? {});
      if (known.length > 0 && !known.includes(str)) {
        unseenCategoryWarnings.push(
          `"${enc.column}" value "${str}" was not seen during training; mapped safely to fallback baseline.`,
        );
      }
    }
  }

  const { matrix } = transformRowsWithEncoders([inputRow], encoders);
  const { predictions, probabilities } = predictWithSerializedModel(serialized, matrix);
  const rawPred = predictions[0] ?? 0;

  // Local feature impact via median/default replacement
  const baselineRow: Record<string, unknown> = {};
  for (const [col, info] of Object.entries(rawFeatureRanges)) {
    baselineRow[col] = info.defaultValue;
  }

  const topDrivers: SinglePredictionOutput['topDrivers'] = [];
  for (const enc of encoders) {
    const perturbed = { ...inputRow, [enc.column]: baselineRow[enc.column] };
    const { matrix: pMat } = transformRowsWithEncoders([perturbed], encoders);
    const pRes = predictWithSerializedModel(serialized, pMat);
    const pVal =
      serialized.task === 'classification' && probabilities && pRes.probabilities
        ? pRes.probabilities[0][Math.round(rawPred)] ?? 0
        : pRes.predictions[0] ?? rawPred;
    const baseVal =
      serialized.task === 'classification' && probabilities
        ? probabilities[0][Math.round(rawPred)] ?? 0
        : rawPred;
    const delta = baseVal - pVal;
    if (Math.abs(delta) > 1e-6) {
      topDrivers.push({
        column: enc.column,
        impact: delta,
        direction: delta >= 0 ? 'lifts' : 'lowers',
      });
    }
  }
  topDrivers.sort((a, b) => Math.abs(b.impact) - Math.abs(a.impact));

  if (serialized.task === 'regression') {
    const q10 = serialized.residualQuantile10 ?? -Math.abs(rawPred * 0.1);
    const q90 = serialized.residualQuantile90 ?? Math.abs(rawPred * 0.1);
    return {
      value: rawPred,
      rawNumeric: rawPred,
      lowBound: rawPred + q10,
      highBound: rawPred + q90,
      outOfRangeWarnings,
      unseenCategoryWarnings,
      topDrivers: topDrivers.slice(0, 5),
    };
  }

  const idx = Math.max(0, Math.min((serialized.classLabels?.length ?? 1) - 1, Math.round(rawPred)));
  const label = serialized.classLabels?.[idx] ?? String(idx);
  const probVec = probabilities?.[0] ?? [];
  const classProbabilities = (serialized.classLabels ?? []).map((lbl, i) => ({
    label: lbl,
    prob: probVec[i] ?? (i === idx ? 1 : 0),
  }));

  return {
    value: label,
    rawNumeric: rawPred,
    confidence: probVec[idx],
    classProbabilities,
    outOfRangeWarnings,
    unseenCategoryWarnings,
    topDrivers: topDrivers.slice(0, 5),
  };
}

export interface BulkValidationError {
  row: number;
  column: string;
  issue: string;
}

export function validateAndPredictBulk(
  rows: Record<string, unknown>[],
  uploadedColumns: string[],
  modelEntry: TrainedModelEntry | SerializedModelPayload,
  encoders: FittedFeatureEncoder[],
): {
  valid: boolean;
  errors: BulkValidationError[];
  unknownColumns: string[];
  scoredRows: Record<string, unknown>[];
} {
  const serialized = 'serialized' in modelEntry ? modelEntry.serialized : modelEntry;
  const requiredCols = encoders.map((e) => e.column);
  const uploadedSet = new Set(uploadedColumns);
  const missingCols = requiredCols.filter((c) => !uploadedSet.has(c));
  const unknownColumns = uploadedColumns.filter((c) => !requiredCols.includes(c));

  if (missingCols.length > 0) {
    return {
      valid: false,
      errors: missingCols.map((c) => ({ row: 0, column: c, issue: `Missing required feature column "${c}".` })),
      unknownColumns,
      scoredRows: [],
    };
  }

  const errors: BulkValidationError[] = [];
  for (let i = 0; i < rows.length; i++) {
    const row = rows[i];
    for (const enc of encoders) {
      if (enc.kind === 'numeric') {
        const val = row[enc.column];
        if (!isMissingValue(val) && parseNumericValue(val) === null) {
          errors.push({
            row: i + 1,
            column: enc.column,
            issue: `Invalid numeric value "${String(val)}".`,
          });
        }
      }
    }
    if (errors.length >= 100) break;
  }

  if (errors.length > 0) {
    return { valid: false, errors, unknownColumns, scoredRows: [] };
  }

  const { matrix } = transformRowsWithEncoders(rows, encoders);
  const { predictions, probabilities } = predictWithSerializedModel(serialized, matrix);

  const scoredRows = rows.map((row, idx) => {
    const raw = predictions[idx] ?? 0;
    if (serialized.task === 'regression') {
      const q10 = serialized.residualQuantile10 ?? 0;
      const q90 = serialized.residualQuantile90 ?? 0;
      return {
        ...row,
        Predicted_Value: Number(raw.toFixed(2)),
        Interval_Low_80: Number((raw + q10).toFixed(2)),
        Interval_High_80: Number((raw + q90).toFixed(2)),
      };
    }
    const clsIdx = Math.max(0, Math.min((serialized.classLabels?.length ?? 1) - 1, Math.round(raw)));
    const label = serialized.classLabels?.[clsIdx] ?? String(clsIdx);
    const conf = probabilities?.[idx]?.[clsIdx];
    return {
      ...row,
      Predicted_Class: label,
      ...(conf !== undefined ? { Confidence: `${(conf * 100).toFixed(1)}%` } : {}),
    };
  });

  return { valid: true, errors: [], unknownColumns, scoredRows };
}

export function generateMarkdownReport(result: TrainingRunResult): string {
  const best = result.models.find((m) => m.key === result.bestModelKey) ?? result.models[0];
  const lines: string[] = [
    `# Model Evaluation Report — ${result.datasetTitle}`,
    '',
    `- **Task**: ${result.task}`,
    `- **Target Column**: \`${result.targetColumn}\``,
    `- **Best Model**: **${best.name}**`,
    `- **Training Time**: ${(result.totalTimeMs / 1000).toFixed(2)}s`,
    `- **Dataset Summary**: ${result.preparedSummary.rowsBefore} raw rows → ${result.preparedSummary.rowsAfter} clean rows, ${result.preparedSummary.encodedFeatureCount} model features`,
    '',
    '## Leaderboard',
    '',
  ];

  if (result.task === 'regression') {
    lines.push('| Model | 5-Fold CV R² | Test R² | Test MAE | Test RMSE | Baseline MAE |');
    lines.push('| :--- | :---: | :---: | :---: | :---: | :---: |');
    for (const m of result.models) {
      lines.push(
        `| ${m.name} | ${m.cvScoreMean.toFixed(4)} (±${m.cvScoreStd.toFixed(4)}) | ${(m.testMetrics.r2 ?? 0).toFixed(4)} | ${(m.testMetrics.mae ?? 0).toFixed(2)} | ${(m.testMetrics.rmse ?? 0).toFixed(2)} | ${(m.testMetrics.baselineMae ?? 0).toFixed(2)} |`,
      );
    }
  } else {
    lines.push('| Model | 5-Fold CV Acc | Test Acc | Macro-F1 | ROC-AUC | Majority Baseline |');
    lines.push('| :--- | :---: | :---: | :---: | :---: | :---: |');
    for (const m of result.models) {
      lines.push(
        `| ${m.name} | ${(m.cvScoreMean * 100).toFixed(1)}% | ${((m.testMetrics.accuracy ?? 0) * 100).toFixed(1)}% | ${(m.testMetrics.f1 ?? 0).toFixed(4)} | ${(m.testMetrics.rocAuc ?? 0).toFixed(4)} | ${((m.testMetrics.baselineAccuracy ?? 0) * 100).toFixed(1)}% |`,
      );
    }
  }

  lines.push('', '## Top Feature Importances (Best Model)', '');
  for (const fi of best.featureImportance.slice(0, 10)) {
    lines.push(`- \`${fi.feature}\`: ${(fi.importance * 100).toFixed(1)}%`);
  }

  lines.push('', '## Preprocessing & Assumptions', '');
  for (const step of result.preparedSummary.stepsPlainEnglish) {
    lines.push(`- ${step}`);
  }
  if (result.honestWarnings.length > 0) {
    lines.push('', '## Model Warnings', '');
    for (const w of result.honestWarnings) lines.push(`- ${w}`);
  }
  lines.push(
    '',
    '## Limitations',
    '- Predictions are statistical estimates fitted on the uploaded sample; tree models cannot extrapolate beyond observed training feature ranges.',
    '- All processing and training executed 100% client-side in your browser.',
  );

  return lines.join('\n');
}
