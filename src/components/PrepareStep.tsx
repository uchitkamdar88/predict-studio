import React from 'react';
import type { DatasetProfile, PrepareConfig, PreparedSplit } from '../types';

interface PrepareStepProps {
  profile: DatasetProfile;
  config: PrepareConfig;
  prepared: PreparedSplit | null;
  errorMsg: string | null;
  onChangeConfig: (next: PrepareConfig) => void;
  onBack: () => void;
  onContinue: () => void;
}

export const PrepareStep: React.FC<PrepareStepProps> = ({
  profile,
  config,
  prepared,
  errorMsg,
  onChangeConfig,
  onBack,
  onContinue,
}) => {
  return (
    <div className="space-y-6">
      <section className="surface-card p-5 sm:p-6">
        <h2 className="text-lg font-bold text-[var(--text-primary)]">
          3. Automatic Data Preparation (Zero Leakage)
        </h2>
        <p className="mt-1 text-sm text-[var(--text-muted)]">
          All imputers, outlier bounds, category encoders, and scalers are fitted strictly on the training split
          after splitting, preventing future or test leakage.
        </p>

        {/* Toggles */}
        <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-3">
          <label className="surface-muted flex min-h-[44px] cursor-pointer items-center gap-2.5 p-3 text-sm font-medium text-[var(--text-primary)]">
            <input
              type="checkbox"
              checked={config.capOutliers}
              onChange={(e) => onChangeConfig({ ...config, capOutliers: e.target.checked })}
              className="h-4 w-4"
            />
            Cap outliers (1.5 &times; IQR)
          </label>

          <label className="surface-muted flex min-h-[44px] cursor-pointer items-center gap-2.5 p-3 text-sm font-medium text-[var(--text-primary)]">
            <input
              type="checkbox"
              checked={config.addMissingFlags}
              onChange={(e) => onChangeConfig({ ...config, addMissingFlags: e.target.checked })}
              className="h-4 w-4"
            />
            Add missing flags (&gt;5% null)
          </label>

          <label
            className={`surface-muted flex min-h-[44px] items-center gap-2.5 p-3 text-sm font-medium ${
              profile.timeColumn
                ? 'cursor-pointer text-[var(--text-primary)]'
                : 'cursor-not-allowed text-[var(--text-muted)] opacity-60'
            }`}
          >
            <input
              type="checkbox"
              disabled={!profile.timeColumn}
              checked={config.useTimeSplit && Boolean(profile.timeColumn)}
              onChange={(e) => onChangeConfig({ ...config, useTimeSplit: e.target.checked })}
              className="h-4 w-4"
            />
            Time-ordered split {profile.timeColumn ? `(${profile.timeColumn})` : '(no date/year col)'}
          </label>
        </div>

        {errorMsg && (
          <div
            role="alert"
            className="mt-4 rounded-xl border border-[var(--status-error-border)] bg-[var(--status-error-bg)] p-4 text-sm text-[var(--status-error-text)]"
          >
            <strong>Preparation blocked:</strong> {errorMsg}
          </div>
        )}

        {prepared && (
          <>
            {/* Before / After Summary Cards */}
            <div className="mt-5 grid grid-cols-2 gap-3 sm:grid-cols-4">
              <div className="surface-muted p-3">
                <div className="text-[11px] font-bold uppercase text-[var(--text-muted)]">Rows Before → After</div>
                <div className="mt-1 text-lg font-extrabold text-[var(--text-primary)]">
                  {prepared.summary.rowsBefore.toLocaleString()} → {prepared.summary.rowsAfter.toLocaleString()}
                </div>
              </div>
              <div className="surface-muted p-3">
                <div className="text-[11px] font-bold uppercase text-[var(--text-muted)]">Train / Test Split</div>
                <div className="mt-1 text-lg font-extrabold text-[var(--text-primary)]">
                  {prepared.XTrain.length.toLocaleString()} / {prepared.XTest.length.toLocaleString()}
                </div>
              </div>
              <div className="surface-muted p-3">
                <div className="text-[11px] font-bold uppercase text-[var(--text-muted)]">Duplicates / Missing Target</div>
                <div className="mt-1 text-lg font-extrabold text-[var(--text-primary)]">
                  {prepared.summary.duplicatesRemoved} / {prepared.summary.missingTargetRowsDropped}
                </div>
              </div>
              <div className="surface-muted p-3">
                <div className="text-[11px] font-bold uppercase text-[var(--text-muted)]">Model Features</div>
                <div className="mt-1 text-lg font-extrabold text-[var(--text-primary)]">
                  {prepared.summary.encodedFeatureCount}
                </div>
              </div>
            </div>

            {/* Plain English Steps */}
            <div className="mt-5 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-muted)] p-4">
              <h3 className="text-xs font-bold uppercase tracking-wider text-[var(--text-muted)]">
                What Was Done (Plain Language)
              </h3>
              <ul className="mt-2 list-disc space-y-1.5 pl-5 text-sm text-[var(--text-primary)]">
                {prepared.summary.stepsPlainEnglish.map((step, i) => (
                  <li key={i}>{step}</li>
                ))}
              </ul>
            </div>
          </>
        )}

        <div className="mt-6 flex flex-col gap-2 sm:flex-row sm:justify-between">
          <button type="button" onClick={onBack} className="btn-secondary w-full sm:w-auto">
            Back to Understand
          </button>
          <button
            type="button"
            disabled={!prepared || Boolean(errorMsg)}
            onClick={onContinue}
            className="btn-primary w-full sm:w-auto"
          >
            Continue to Train Models
          </button>
        </div>
      </section>
    </div>
  );
};
