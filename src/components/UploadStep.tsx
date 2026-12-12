import React, { useRef, useState } from 'react';
import { parseCsvText, parseUploadedFile, parseXlsxBuffer, type ParseResult } from '../data/parser';
import type { RawDataset } from '../types';

export interface SampleSpec {
  id: 'bmw' | 'houses' | 'restaurant';
  title: string;
  subtitle: string;
  path: string;
  isBmwDemo?: boolean;
}

export const SAMPLE_DATASETS: SampleSpec[] = [
  {
    id: 'bmw',
    title: 'BMW Sales Demo',
    subtitle: '10,050 rows · Dealership sales, prices, marketing, cities',
    path: '/samples/bmw_sales_data.csv',
    isBmwDemo: true,
  },
  {
    id: 'houses',
    title: 'House Prices',
    subtitle: '1,000 rows · Sqft, bedrooms, city, age, INR valuation',
    path: '/samples/house_prices.csv',
  },
  {
    id: 'restaurant',
    title: 'Restaurant Sales',
    subtitle: '1,000 rows · Daily revenue, footfall, marketing, branches',
    path: '/samples/restaurant_sales.csv',
  },
];

interface UploadStepProps {
  dataset: RawDataset | null;
  onDatasetReady: (dataset: RawDataset) => void;
  onContinue: () => void;
  onNotify: (msg: string, tone?: 'info' | 'error') => void;
}

export const UploadStep: React.FC<UploadStepProps> = ({
  dataset,
  onDatasetReady,
  onContinue,
  onNotify,
}) => {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [sheetPicker, setSheetPicker] = useState<Extract<ParseResult, { kind: 'pick_sheet' }> | null>(null);

  const handleFile = async (file: File, chosenSheet?: string) => {
    setErrorMsg(null);
    setLoading(true);
    try {
      const result = await parseUploadedFile(file, chosenSheet);
      if (result.kind === 'pick_sheet') {
        setSheetPicker(result);
        setLoading(false);
        return;
      }
      setSheetPicker(null);
      onDatasetReady(result.dataset);
      onNotify(`Loaded "${result.dataset.sourceLabel}" (${result.dataset.rows.length.toLocaleString()} rows).`);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setErrorMsg(msg);
      onNotify(msg, 'error');
    } finally {
      setLoading(false);
    }
  };

  const handleSheetSelect = async (sheetName: string) => {
    if (!sheetPicker) return;
    setLoading(true);
    setErrorMsg(null);
    try {
      const res = await parseXlsxBuffer(sheetPicker.buffer, sheetPicker.fileName, sheetPicker.fileSizeBytes, sheetName);
      if (res.kind === 'ok') {
        setSheetPicker(null);
        onDatasetReady(res.dataset);
        onNotify(`Loaded sheet "${sheetName}" (${res.dataset.rows.length.toLocaleString()} rows).`);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  };

  const loadSample = async (sample: SampleSpec) => {
    setErrorMsg(null);
    setLoading(true);
    setSheetPicker(null);
    try {
      const resp = await fetch(sample.path);
      if (!resp.ok) throw new Error(`Unable to fetch sample "${sample.title}".`);
      const text = await resp.text();
      const parsed = parseCsvText(
        text,
        `${sample.id}.csv`,
        new Blob([text]).size,
        [],
        'UTF-8',
        sample.isBmwDemo,
      );
      onDatasetReady(parsed);
      onNotify(`Loaded ${sample.title} (${parsed.rows.length.toLocaleString()} rows).`);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setErrorMsg(msg);
      onNotify(msg, 'error');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Landing Hero */}
      <section className="rounded-2xl border border-[#0066B1]/30 bg-gradient-to-br from-[#09121F] via-[#0F223F] to-[#003D7A] p-5 text-white shadow-lg sm:p-8">
        <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
          <div className="max-w-2xl space-y-2">
            <p className="text-xs font-bold uppercase tracking-widest text-sky-300">
              Zero Backend · Zero Cost · Zero Data Upload
            </p>
            <h1 className="text-[var(--text-xl)] font-extrabold leading-tight text-white">
              Universal Predict-Anything Workbench
            </h1>
            <p className="text-sm text-slate-200 sm:text-base">
              Drop any CSV, TSV, Excel, or JSON dataset. PredictStudio automatically profiles columns,
              cleans without train/test leakage, trains regression or classification models inside a Web Worker,
              and generates an interactive prediction &amp; bulk-scoring studio.
            </p>
            <p className="text-xs font-medium text-sky-200">
              Privacy guarantee: your data never leaves your browser. Everything executes locally in JavaScript.
            </p>
          </div>
          <div className="shrink-0">
            <button
              type="button"
              onClick={() => loadSample(SAMPLE_DATASETS[0])}
              disabled={loading}
              className="btn-primary w-full !bg-white !text-[#09121F] hover:!bg-sky-50 sm:w-auto"
            >
              Try the Demo (BMW Sales)
            </button>
          </div>
        </div>
      </section>

      {/* Dropzone */}
      <section className="surface-card p-5 sm:p-6">
        <h2 className="text-lg font-bold text-[var(--text-primary)]">1. Upload Your Dataset</h2>
        <p className="mt-1 text-sm text-[var(--text-muted)]">
          Supports <code>.csv</code>, <code>.tsv</code>, <code>.xlsx</code>, and <code>.json</code> up to 20 MB
          (auto-sampled to 50,000 rows &times; 60 columns if larger).
        </p>

        <div
          role="button"
          tabIndex={0}
          aria-label="Upload dataset file by clicking or dragging and dropping"
          onClick={() => inputRef.current?.click()}
          onKeyDown={(e) => {
            if (e.key === 'Enter' || e.key === ' ') {
              e.preventDefault();
              inputRef.current?.click();
            }
          }}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            const dropped = e.dataTransfer.files?.[0];
            if (dropped) void handleFile(dropped);
          }}
          className={`mt-4 flex min-h-[140px] cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed p-6 text-center transition ${
            dragging
              ? 'border-[#0066B1] bg-[var(--status-info-bg)]'
              : 'border-[var(--border-strong)] bg-[var(--bg-surface-muted)] hover:border-[#0066B1]'
          }`}
        >
          <p className="text-base font-semibold text-[var(--text-primary)]">
            {loading ? 'Parsing dataset...' : 'Drag and drop a file here, or click to browse'}
          </p>
          <p className="mt-1 text-xs text-[var(--text-muted)]">
            Auto-detects comma/semicolon/tab delimiters, BOM, UTF-8/Latin-1 encodings, and multi-sheet Excel workbooks.
          </p>
          <input
            ref={inputRef}
            data-testid="file-upload-input"
            type="file"
            accept=".csv,.tsv,.txt,.xlsx,.xls,.json"
            className="sr-only"
            onChange={(e) => {
              const chosen = e.target.files?.[0];
              if (chosen) void handleFile(chosen);
              e.target.value = '';
            }}
          />
        </div>

        {/* Multi-sheet Excel picker */}
        {sheetPicker && (
          <div className="mt-4 rounded-xl border border-[var(--status-info-border)] bg-[var(--status-info-bg)] p-4">
            <h3 className="text-sm font-bold text-[var(--status-info-text)]">
              Multi-Sheet Workbook Detected ({sheetPicker.fileName})
            </h3>
            <p className="mt-1 text-xs text-[var(--status-info-text)]">
              Choose which worksheet to import:
            </p>
            <div className="mt-3 flex flex-wrap gap-2">
              {sheetPicker.sheetNames.map((sheet) => (
                <button
                  key={sheet}
                  type="button"
                  onClick={() => void handleSheetSelect(sheet)}
                  className="btn-primary !min-h-[44px]"
                >
                  Load "{sheet}"
                </button>
              ))}
            </div>
          </div>
        )}

        {/* Friendly Error Box */}
        {errorMsg && (
          <div
            role="alert"
            className="mt-4 rounded-xl border border-[var(--status-error-border)] bg-[var(--status-error-bg)] p-4 text-sm text-[var(--status-error-text)]"
          >
            <strong>Could not load dataset:</strong> {errorMsg}
            <div className="mt-1 text-xs">
              Next action: check the file format/contents or load one of the 3 built-in samples below.
            </div>
          </div>
        )}

        {/* 3 Built-In Samples */}
        <div className="mt-6">
          <h3 className="text-sm font-bold uppercase tracking-wider text-[var(--text-muted)]">
            Or Try a Built-In Sample Dataset
          </h3>
          <div className="mt-3 grid grid-cols-1 gap-3 md:grid-cols-3">
            {SAMPLE_DATASETS.map((s) => (
              <div key={s.id} className="surface-muted flex flex-col justify-between p-4">
                <div>
                  <div className="text-sm font-bold text-[var(--text-primary)]">{s.title}</div>
                  <p className="mt-1 text-xs text-[var(--text-muted)]">{s.subtitle}</p>
                  {s.isBmwDemo && (
                    <p className="mt-2 rounded border border-[var(--status-warn-border)]/40 bg-[var(--status-warn-bg)] p-2 text-[11px] leading-snug text-[var(--status-warn-text)]">
                      Synthetic dataset generated with ChatGPT for learning/portfolio use — NOT real BMW sales data. Not affiliated with or endorsed by BMW.
                    </p>
                  )}
                </div>
                <button
                  type="button"
                  disabled={loading}
                  onClick={() => void loadSample(s)}
                  className="btn-secondary mt-3 w-full"
                >
                  Load {s.title}
                </button>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Loaded Preview */}
      {dataset && (
        <section className="surface-card p-5 sm:p-6">
          <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <h3 className="text-base font-bold text-[var(--text-primary)]">
                Loaded: {dataset.sourceLabel}
              </h3>
              <p className="text-xs text-[var(--text-muted)]">
                {dataset.rows.length.toLocaleString()} rows &times; {dataset.columns.length} columns
                {dataset.delimiter ? ` · Delimiter: ${dataset.delimiter}` : ''}
                {dataset.encoding ? ` · Encoding: ${dataset.encoding}` : ''}
              </p>
            </div>
            <button
              type="button"
              onClick={onContinue}
              disabled={dataset.rows.length < 4}
              className="btn-primary w-full sm:w-auto"
            >
              Continue to Understand Schema
            </button>
          </div>

          {dataset.rows.length < 4 && (
            <div
              role="alert"
              className="mt-3 rounded-lg border border-[var(--status-warn-border)] bg-[var(--status-warn-bg)] p-3 text-xs text-[var(--status-warn-text)]"
            >
              At least 4 rows are needed to split into training and validation sets. Upload a larger dataset or pick a sample above.
            </div>
          )}

          {dataset.warnings.length > 0 && (
            <ul className="mt-3 space-y-1">
              {dataset.warnings.map((w, i) => (
                <li
                  key={i}
                  className="rounded-lg border border-[var(--status-warn-border)]/40 bg-[var(--status-warn-bg)] px-3 py-2 text-xs text-[var(--status-warn-text)]"
                >
                  {w}
                </li>
              ))}
            </ul>
          )}

          <div className="table-scroll mt-4 rounded-lg border border-[var(--border-subtle)]">
            <table className="min-w-full border-collapse text-left text-xs">
              <thead className="bg-[var(--bg-surface-muted)] text-[var(--text-secondary)]">
                <tr>
                  {dataset.columns.map((col) => (
                    <th key={col} className="whitespace-nowrap border-b border-[var(--border-subtle)] px-3 py-2 font-semibold">
                      {col}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {dataset.rows.slice(0, 6).map((row, idx) => (
                  <tr key={idx} className="border-b border-[var(--border-subtle)] last:border-b-0">
                    {dataset.columns.map((col) => (
                      <td key={col} className="max-w-[180px] truncate whitespace-nowrap px-3 py-2 text-[var(--text-primary)]">
                        {String(row[col] ?? '')}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
};
