import React, { useMemo, useState } from 'react';
import { parseUploadedFile } from '../data/parser';
import {
  generateMarkdownReport,
  predictSingleRecord,
  validateAndPredictBulk,
  type BulkValidationError,
} from '../ml/predict';
import type {
  FittedFeatureEncoder,
  PreparedSplit,
  SerializedModelPayload,
  TrainingRunResult,
} from '../types';

interface PredictStepProps {
  trainingResult: TrainingRunResult;
  onBack: () => void;
  onNotify: (msg: string, tone?: 'info' | 'error') => void;
}

interface ExportedModelBundle {
  bundleVersion: '1.0.0';
  targetColumn: string;
  datasetTitle: string;
  model: SerializedModelPayload;
  encoders: FittedFeatureEncoder[];
  rawFeatureRanges: PreparedSplit['rawFeatureRanges'];
}

function downloadBlob(content: string, filename: string, mime: string): void {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

export const PredictStep: React.FC<PredictStepProps> = ({
  trainingResult,
  onBack,
  onNotify,
}) => {
  const [selectedModelKey, setSelectedModelKey] = useState(trainingResult.bestModelKey);
  const [importedBundle, setImportedBundle] = useState<ExportedModelBundle | null>(null);

  const initialInputs = useMemo(() => {
    const map: Record<string, string | number> = {};
    for (const [col, info] of Object.entries(trainingResult.rawFeatureRanges)) {
      map[col] = info.defaultValue;
    }
    return map;
  }, [trainingResult]);

  const [inputs, setInputs] = useState<Record<string, string | number>>(initialInputs);

  const activeEncoders = importedBundle ? importedBundle.encoders : trainingResult.encoders;
  const activeRanges = importedBundle ? importedBundle.rawFeatureRanges : trainingResult.rawFeatureRanges;
  const activeModelEntry = importedBundle
    ? importedBundle.model
    : trainingResult.models.find((m) => m.key === selectedModelKey) ?? trainingResult.models[0];

  const activeModelName = 'serialized' in activeModelEntry ? activeModelEntry.name : activeModelEntry.name;

  // Live single prediction
  const prediction = useMemo(
    () => predictSingleRecord(activeModelEntry, activeEncoders, activeRanges, inputs),
    [activeModelEntry, activeEncoders, activeRanges, inputs],
  );

  // Top numeric feature for the "What-if" slider
  const topNumericFeature = useMemo(() => {
    const numCols = Object.entries(activeRanges).filter(
      ([, info]) => info.kind === 'numeric' && info.min !== undefined && info.max !== undefined && info.max > info.min,
    );
    if (numCols.length === 0) return null;
    const best = trainingResult.models.find((m) => m.key === trainingResult.bestModelKey) ?? trainingResult.models[0];
    for (const fi of best.featureImportance) {
      const match = numCols.find(([col]) => fi.feature === col || fi.feature.startsWith(`${col}_`));
      if (match) return { name: match[0], ...match[1] };
    }
    const [firstCol, firstInfo] = numCols[0];
    return { name: firstCol, ...firstInfo };
  }, [activeRanges, trainingResult]);

  // Bulk prediction state
  const [bulkScored, setBulkScored] = useState<Record<string, unknown>[] | null>(null);
  const [bulkErrors, setBulkErrors] = useState<BulkValidationError[]>([]);
  const [bulkUnknownCols, setBulkUnknownCols] = useState<string[]>([]);
  const [bulkErrorMsg, setBulkErrorMsg] = useState<string | null>(null);

  const handleBulkUpload = async (file: File) => {
    setBulkScored(null);
    setBulkErrors([]);
    setBulkUnknownCols([]);
    setBulkErrorMsg(null);
    try {
      const parsed = await parseUploadedFile(file);
      if (parsed.kind !== 'ok') {
        setBulkErrorMsg('Please upload a single-sheet CSV/TSV/JSON or first-sheet XLSX for bulk scoring.');
        return;
      }
      const res = validateAndPredictBulk(
        parsed.dataset.rows,
        parsed.dataset.columns,
        activeModelEntry,
        activeEncoders,
      );
      setBulkUnknownCols(res.unknownColumns);
      if (!res.valid) {
        setBulkErrors(res.errors);
        onNotify(`Bulk validation found ${res.errors.length} issue(s).`, 'error');
        return;
      }
      setBulkScored(res.scoredRows);
      onNotify(`Scored ${res.scoredRows.length.toLocaleString()} rows.`);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setBulkErrorMsg(msg);
      onNotify(msg, 'error');
    }
  };

  const handleExportModel = () => {
    const serialized =
      'serialized' in activeModelEntry ? activeModelEntry.serialized : activeModelEntry;
    const bundle: ExportedModelBundle = {
      bundleVersion: '1.0.0',
      targetColumn: trainingResult.targetColumn,
      datasetTitle: trainingResult.datasetTitle,
      model: serialized,
      encoders: activeEncoders,
      rawFeatureRanges: activeRanges,
    };
    downloadBlob(
      JSON.stringify(bundle, null, 2),
      `${trainingResult.targetColumn.toLowerCase()}_${serialized.key}_model.json`,
      'application/json',
    );
    onNotify('Exported trained model JSON.');
  };

  const handleImportModel = async (file: File) => {
    try {
      const text = await file.text();
      const parsed = JSON.parse(text) as ExportedModelBundle;
      if (!parsed.model || !Array.isArray(parsed.encoders) || !parsed.rawFeatureRanges) {
        throw new Error('Invalid exported model JSON structure.');
      }
      setImportedBundle(parsed);
      onNotify(`Imported model "${parsed.model.name}" from JSON.`);
    } catch (err) {
      onNotify(err instanceof Error ? err.message : 'Failed to import model JSON.', 'error');
    }
  };

  const handleDownloadMarkdown = () => {
    const md = generateMarkdownReport(trainingResult);
    downloadBlob(md, 'model_evaluation_report.md', 'text/markdown');
    onNotify('Downloaded plain Markdown model report.');
  };

  const handleDownloadBulkCsv = () => {
    if (!bulkScored || bulkScored.length === 0) return;
    const cols = Object.keys(bulkScored[0]);
    const csvLines = [
      cols.join(','),
      ...bulkScored.map((row) =>
        cols
          .map((c) => {
            const s = String(row[c] ?? '');
            return s.includes(',') || s.includes('"') ? `"${s.replace(/"/g, '""')}"` : s;
          })
          .join(','),
      ),
    ];
    downloadBlob(csvLines.join('\n'), 'bulk_predictions.csv', 'text/csv');
  };

  return (
    <div className="space-y-6">
      {/* Main Single Prediction Studio */}
      <section className="surface-card p-5 sm:p-6">
        <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h2 className="text-lg font-bold text-[var(--text-primary)]">
              5. Interactive Prediction Studio — Target: {trainingResult.targetColumn}
            </h2>
            <p className="text-sm text-[var(--text-muted)]">
              Adjust inputs below to predict live, test what-if sensitivity, compare all trained models, or score a batch CSV.
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            <button type="button" onClick={handleExportModel} className="btn-secondary">
              Export Model JSON
            </button>
            <label className="btn-secondary cursor-pointer">
              Import Model JSON
              <input
                type="file"
                accept=".json"
                data-testid="import-model-input"
                className="sr-only"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) void handleImportModel(f);
                  e.target.value = '';
                }}
              />
            </label>
            <button type="button" onClick={handleDownloadMarkdown} className="btn-secondary">
              Download Report (.md)
            </button>
          </div>
        </div>

        {importedBundle && (
          <div className="mt-4 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[var(--status-info-border)] bg-[var(--status-info-bg)] p-3 text-xs text-[var(--status-info-text)]">
            <span>
              Using imported JSON model: <strong>{importedBundle.model.name}</strong> (target: {importedBundle.targetColumn})
            </span>
            <button
              type="button"
              onClick={() => setImportedBundle(null)}
              className="font-bold underline"
            >
              Switch back to session models
            </button>
          </div>
        )}

        {!importedBundle && (
          <div className="mt-4 max-w-sm">
            <label htmlFor="active-model-select" className="block text-xs font-bold uppercase tracking-wider text-[var(--text-muted)]">
              Active Model
            </label>
            <select
              id="active-model-select"
              value={selectedModelKey}
              onChange={(e) => setSelectedModelKey(e.target.value as any)}
              className="field-input mt-1"
            >
              {trainingResult.models.map((m) => (
                <option key={m.key} value={m.key}>
                  {m.name} {m.key === trainingResult.bestModelKey ? '(Best)' : ''}
                </option>
              ))}
            </select>
          </div>
        )}

        {/* Result Card */}
        <div
          data-testid="prediction-result-card"
          className="mt-5 rounded-2xl border border-[#0066B1]/30 bg-gradient-to-br from-[#003262] via-[#0066B1] to-[#0284C7] p-5 text-center text-white shadow-lg sm:p-7"
        >
          <div className="text-xs font-bold uppercase tracking-widest text-sky-100">
            {activeModelName} · Predicted {trainingResult.targetColumn}
          </div>
          <div className="mt-2 text-3xl font-extrabold tracking-tight sm:text-5xl">
            {typeof prediction.value === 'number'
              ? prediction.value.toLocaleString(undefined, { maximumFractionDigits: 2 })
              : prediction.value}
          </div>
          {prediction.lowBound !== undefined && prediction.highBound !== undefined && (
            <div className="mt-2 text-sm font-medium text-sky-100">
              80% Uncertainty Range:{' '}
              <strong>
                {prediction.lowBound.toLocaleString(undefined, { maximumFractionDigits: 2 })} –{' '}
                {prediction.highBound.toLocaleString(undefined, { maximumFractionDigits: 2 })}
              </strong>
            </div>
          )}
          {prediction.confidence !== undefined && (
            <div className="mt-2 text-sm font-medium text-sky-100">
              Confidence: <strong>{(prediction.confidence * 100).toFixed(1)}%</strong>
            </div>
          )}
        </div>

        {/* Out-of-range & Unseen warnings */}
        {(prediction.outOfRangeWarnings.length > 0 || prediction.unseenCategoryWarnings.length > 0) && (
          <div className="mt-4 space-y-2">
            {prediction.outOfRangeWarnings.map((w, i) => (
              <div key={`oor-${i}`} className="rounded-lg border border-[var(--status-warn-border)]/60 bg-[var(--status-warn-bg)] p-3 text-xs text-[var(--status-warn-text)]">
                <strong>Extrapolation warning:</strong> {w}
              </div>
            ))}
            {prediction.unseenCategoryWarnings.map((w, i) => (
              <div key={`unseen-${i}`} className="rounded-lg border border-[var(--status-info-border)]/40 bg-[var(--status-info-bg)] p-3 text-xs text-[var(--status-info-text)]">
                {w}
              </div>
            ))}
          </div>
        )}

        {/* What-If Slider */}
        {topNumericFeature && topNumericFeature.min !== undefined && topNumericFeature.max !== undefined && (
          <div className="mt-5 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-muted)] p-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <label htmlFor="what-if-slider" className="text-sm font-bold text-[var(--text-primary)]">
                What-If Sensitivity Slider: {topNumericFeature.name}
              </label>
              <span className="text-sm font-bold text-[#0066B1]">
                {Number(inputs[topNumericFeature.name] ?? topNumericFeature.defaultValue).toLocaleString()}
              </span>
            </div>
            <input
              id="what-if-slider"
              type="range"
              min={topNumericFeature.min}
              max={topNumericFeature.max}
              step={Math.max(0.01, (topNumericFeature.max - topNumericFeature.min) / 100)}
              value={Number(inputs[topNumericFeature.name] ?? topNumericFeature.defaultValue)}
              onChange={(e) =>
                setInputs((prev) => ({
                  ...prev,
                  [topNumericFeature.name]: Number(e.target.value),
                }))
              }
              className="mt-2 h-8 w-full cursor-pointer"
            />
            <div className="flex justify-between text-[11px] text-[var(--text-muted)]">
              <span>Min: {topNumericFeature.min.toLocaleString()}</span>
              <span>Median: {(topNumericFeature.median ?? 0).toLocaleString()}</span>
              <span>Max: {topNumericFeature.max.toLocaleString()}</span>
            </div>
          </div>
        )}

        {/* Auto-Generated Input Form */}
        <div className="mt-5 grid grid-cols-1 gap-4 sm:grid-cols-2">
          {Object.entries(activeRanges).map(([col, info]) => (
            <div key={col}>
              <label htmlFor={`input-${col}`} className="block text-xs font-bold uppercase tracking-wider text-[var(--text-muted)]">
                {col}
                {info.kind === 'numeric' && info.min !== undefined && info.max !== undefined && (
                  <span className="ml-1 font-normal lowercase opacity-80">
                    ({info.min.toLocaleString()} – {info.max.toLocaleString()})
                  </span>
                )}
              </label>
              {info.kind === 'categorical' || info.kind === 'boolean' ? (
                <select
                  id={`input-${col}`}
                  value={String(inputs[col] ?? info.defaultValue)}
                  onChange={(e) => setInputs((prev) => ({ ...prev, [col]: e.target.value }))}
                  className="field-input mt-1"
                >
                  {(info.options ?? [String(info.defaultValue)]).map((opt) => (
                    <option key={opt} value={opt}>
                      {opt}
                    </option>
                  ))}
                </select>
              ) : info.kind === 'date' ? (
                <input
                  id={`input-${col}`}
                  type="date"
                  value={String(inputs[col] ?? info.defaultValue)}
                  onChange={(e) => setInputs((prev) => ({ ...prev, [col]: e.target.value }))}
                  className="field-input mt-1"
                />
              ) : (
                <input
                  id={`input-${col}`}
                  type="number"
                  step="any"
                  value={inputs[col] ?? info.defaultValue}
                  onChange={(e) =>
                    setInputs((prev) => ({
                      ...prev,
                      [col]: e.target.value === '' ? '' : Number(e.target.value),
                    }))
                  }
                  className="field-input mt-1"
                />
              )}
            </div>
          ))}
        </div>

        {/* Top Drivers + Cross-Model Comparison */}
        <div className="mt-6 grid grid-cols-1 gap-5 lg:grid-cols-2">
          <div className="surface-muted p-4">
            <h3 className="text-sm font-bold text-[var(--text-primary)]">Top Factors Driving This Prediction</h3>
            <ul className="mt-2 space-y-1.5 text-xs text-[var(--text-secondary)]">
              {prediction.topDrivers.length > 0 ? (
                prediction.topDrivers.map((d) => (
                  <li key={d.column}>
                    <strong>{d.column}</strong> {d.direction} the estimate by{' '}
                    <strong>{Math.abs(d.impact).toFixed(2)}</strong> vs baseline median/mode.
                  </li>
                ))
              ) : (
                <li>Inputs match training baseline medians/modes.</li>
              )}
            </ul>
          </div>

          {!importedBundle && (
            <div className="surface-muted p-4">
              <h3 className="text-sm font-bold text-[var(--text-primary)]">Model Comparison on This Input</h3>
              <div className="mt-2 space-y-1.5 text-xs">
                {trainingResult.models.map((m) => {
                  const res = predictSingleRecord(m, activeEncoders, activeRanges, inputs);
                  return (
                    <div key={m.key} className="flex items-center justify-between border-b border-[var(--border-subtle)] pb-1 last:border-b-0">
                      <span className="font-semibold text-[var(--text-primary)]">{m.name}</span>
                      <span className="font-mono text-[var(--text-secondary)]">
                        {typeof res.value === 'number'
                          ? res.value.toLocaleString(undefined, { maximumFractionDigits: 2 })
                          : res.value}
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      </section>

      {/* Bulk Predict Section */}
      <section className="surface-card p-5 sm:p-6">
        <h3 className="text-base font-bold text-[var(--text-primary)]">Bulk CSV Scoring</h3>
        <p className="mt-1 text-xs text-[var(--text-muted)]">
          Upload a new CSV/TSV/JSON/XLSX containing the feature columns ({activeEncoders.map((e) => e.column).join(', ')}) to score rows in batch.
        </p>

        <div className="mt-3">
          <label className="btn-secondary cursor-pointer">
            Upload File for Bulk Prediction
            <input
              type="file"
              data-testid="bulk-upload-input"
              accept=".csv,.tsv,.json,.xlsx"
              className="sr-only"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) void handleBulkUpload(f);
                e.target.value = '';
              }}
            />
          </label>
        </div>

        {bulkErrorMsg && (
          <div role="alert" className="mt-3 rounded-lg border border-[var(--status-error-border)] bg-[var(--status-error-bg)] p-3 text-xs text-[var(--status-error-text)]">
            {bulkErrorMsg}
          </div>
        )}

        {bulkUnknownCols.length > 0 && (
          <div className="mt-3 rounded-lg border border-[var(--status-warn-border)]/50 bg-[var(--status-warn-bg)] p-3 text-xs text-[var(--status-warn-text)]">
            Ignored unknown column(s): {bulkUnknownCols.join(', ')}
          </div>
        )}

        {bulkErrors.length > 0 && (
          <div role="alert" className="mt-3 rounded-lg border border-[var(--status-error-border)] bg-[var(--status-error-bg)] p-3 text-xs text-[var(--status-error-text)]">
            <strong>Validation Report ({bulkErrors.length} error(s)):</strong>
            <ul className="mt-1 list-disc pl-5">
              {bulkErrors.slice(0, 10).map((err, i) => (
                <li key={i}>
                  Row {err.row} · <code>{err.column}</code>: {err.issue}
                </li>
              ))}
            </ul>
          </div>
        )}

        {bulkScored && (
          <div className="mt-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-bold text-[var(--status-success-text)]">
                Scored {bulkScored.length.toLocaleString()} row(s) successfully.
              </span>
              <button type="button" onClick={handleDownloadBulkCsv} className="btn-primary">
                Download Scored CSV
              </button>
            </div>
            <div className="table-scroll rounded-lg border border-[var(--border-subtle)]">
              <table className="min-w-full border-collapse text-left text-xs">
                <thead className="bg-[var(--bg-surface-muted)]">
                  <tr>
                    {Object.keys(bulkScored[0]).map((c) => (
                      <th key={c} className="whitespace-nowrap border-b border-[var(--border-subtle)] px-3 py-2 font-semibold">
                        {c}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {bulkScored.slice(0, 10).map((row, i) => (
                    <tr key={i} className="border-b border-[var(--border-subtle)] last:border-b-0">
                      {Object.keys(bulkScored[0]).map((c) => (
                        <td key={c} className="whitespace-nowrap px-3 py-2">
                          {String(row[c] ?? '')}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        <div className="mt-6">
          <button type="button" onClick={onBack} className="btn-secondary w-full sm:w-auto">
            Back to Train Models
          </button>
        </div>
      </section>
    </div>
  );
};
