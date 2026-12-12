import React, { useState } from 'react';
import { enhanceProfileWithGemini } from '../data/profiler';
import type { DatasetProfile, TaskType } from '../types';

interface UnderstandStepProps {
  profile: DatasetProfile;
  isBmwDemo?: boolean;
  onUpdateTarget: (target: string, task?: TaskType) => void;
  onUpdateTitle: (title: string) => void;
  onUpdateTimeColumn: (timeCol: string | null) => void;
  onToggleDropColumn: (col: string) => void;
  onBack: () => void;
  onContinue: () => void;
}

export const UnderstandStep: React.FC<UnderstandStepProps> = ({
  profile,
  isBmwDemo,
  onUpdateTarget,
  onUpdateTitle,
  onUpdateTimeColumn,
  onToggleDropColumn,
  onBack,
  onContinue,
}) => {
  const [geminiEnabled, setGeminiEnabled] = useState(false);
  const [geminiKey, setGeminiKey] = useState(() => sessionStorage.getItem('ps_gemini_key') ?? '');
  const [geminiNote, setGeminiNote] = useState<string | null>(null);
  const [geminiLoading, setGeminiLoading] = useState(false);
  const [geminiError, setGeminiError] = useState<string | null>(null);

  const timeCandidates = profile.columns
    .filter((c) => c.name !== profile.selectedTarget && (c.inferredType === 'date' || c.inferredType === 'numeric'))
    .map((c) => c.name);

  const handleGeminiEnhance = async () => {
    setGeminiError(null);
    setGeminiLoading(true);
    try {
      sessionStorage.setItem('ps_gemini_key', geminiKey);
      const res = await enhanceProfileWithGemini(profile, geminiKey);
      if (res.title) onUpdateTitle(res.title);
      if (res.note) setGeminiNote(res.note);
    } catch (err) {
      setGeminiError(err instanceof Error ? err.message : String(err));
    } finally {
      setGeminiLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <section className="surface-card p-5 sm:p-6">
        <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
          <div>
            <span className="inline-block rounded-full border border-[var(--status-info-border)]/40 bg-[var(--status-info-bg)] px-3 py-0.5 text-xs font-bold uppercase tracking-wider text-[var(--status-info-text)]">
              Inferred Domain: {profile.domain.replace('_', ' ')}
            </span>
            <h2 className="mt-2 text-lg font-bold text-[var(--text-primary)]">
              2. Understand Schema &amp; Target
            </h2>
            <p className="text-sm text-[var(--text-muted)]">
              Offline rule-based profiling inspected {profile.rowCount.toLocaleString()} rows across {profile.colCount} columns.
              Accept the suggestions or override any field below.
            </p>
          </div>
        </div>

        {isBmwDemo && (
          <div className="mt-4 rounded-xl border border-[var(--status-warn-border)]/50 bg-[var(--status-warn-bg)] p-3 text-xs text-[var(--status-warn-text)]">
            <strong>About the BMW demo data:</strong> This dataset is synthetic, generated with ChatGPT for learning/portfolio use, and is NOT real BMW sales data. Not affiliated with or endorsed by BMW.
          </div>
        )}

        <div className="mt-5 grid grid-cols-1 gap-4 md:grid-cols-2">
          <div>
            <label htmlFor="dataset-title-input" className="block text-xs font-bold uppercase tracking-wider text-[var(--text-muted)]">
              Dataset Name
            </label>
            <input
              id="dataset-title-input"
              type="text"
              value={profile.suggestedTitle}
              onChange={(e) => onUpdateTitle(e.target.value)}
              className="field-input mt-1.5"
            />
          </div>

          <div>
            <label htmlFor="target-col-select" className="block text-xs font-bold uppercase tracking-wider text-[var(--text-muted)]">
              Target Column (What to Predict)
            </label>
            <select
              id="target-col-select"
              value={profile.selectedTarget}
              onChange={(e) => onUpdateTarget(e.target.value)}
              className="field-input mt-1.5"
            >
              {profile.columns.map((c) => (
                <option key={c.name} value={c.name}>
                  {c.name} ({c.inferredType})
                </option>
              ))}
            </select>
          </div>

          <div>
            <span className="block text-xs font-bold uppercase tracking-wider text-[var(--text-muted)]">
              Task Type
            </span>
            <div className="mt-1.5 grid grid-cols-2 gap-2">
              {(['regression', 'classification'] as TaskType[]).map((t) => (
                <button
                  key={t}
                  type="button"
                  onClick={() => onUpdateTarget(profile.selectedTarget, t)}
                  className={`min-h-[44px] rounded-lg border px-3 text-sm font-semibold capitalize ${
                    profile.task === t
                      ? 'border-[#0066B1] bg-[#0066B1] text-white'
                      : 'border-[var(--border-subtle)] bg-[var(--bg-surface)] text-[var(--text-primary)]'
                  }`}
                >
                  {t}
                </button>
              ))}
            </div>
          </div>

          <div>
            <label htmlFor="time-col-select" className="block text-xs font-bold uppercase tracking-wider text-[var(--text-muted)]">
              Time / Year Column (Optional)
            </label>
            <select
              id="time-col-select"
              value={profile.timeColumn ?? ''}
              onChange={(e) => onUpdateTimeColumn(e.target.value || null)}
              className="field-input mt-1.5"
            >
              <option value="">None (use random/stratified split)</option>
              {timeCandidates.map((col) => (
                <option key={col} value={col}>
                  {col}
                </option>
              ))}
            </select>
          </div>
        </div>

        {/* Ranked Target Suggestions */}
        {profile.targetSuggestions.length > 0 && (
          <div className="mt-5">
            <h3 className="text-xs font-bold uppercase tracking-wider text-[var(--text-muted)]">
              Ranked Target Suggestions (Click to Select)
            </h3>
            <div className="mt-2 flex flex-wrap gap-2">
              {profile.targetSuggestions.slice(0, 4).map((s) => (
                <button
                  key={s.column}
                  type="button"
                  onClick={() => onUpdateTarget(s.column, s.task)}
                  className={`min-h-[44px] rounded-lg border px-3 py-2 text-left text-xs ${
                    profile.selectedTarget === s.column
                      ? 'border-[#0066B1] bg-[var(--status-info-bg)] text-[var(--status-info-text)]'
                      : 'border-[var(--border-subtle)] bg-[var(--bg-surface-muted)] text-[var(--text-primary)]'
                  }`}
                >
                  <div className="font-bold">
                    {s.column} · {s.task}
                  </div>
                  <div className="text-[11px] opacity-80">{s.reasons.join(' · ')}</div>
                </button>
              ))}
            </div>
          </div>
        )}

        {/* Warnings */}
        {(profile.leakageWarnings.length > 0 || profile.imbalanceWarning || profile.globalWarnings.length > 0) && (
          <div className="mt-5 space-y-2">
            {profile.leakageWarnings.map((w, i) => (
              <div key={`leak-${i}`} className="rounded-lg border border-[var(--status-error-border)]/50 bg-[var(--status-error-bg)] p-3 text-xs text-[var(--status-error-text)]">
                <strong>Leakage warning:</strong> {w}
              </div>
            ))}
            {profile.imbalanceWarning && (
              <div className="rounded-lg border border-[var(--status-warn-border)]/50 bg-[var(--status-warn-bg)] p-3 text-xs text-[var(--status-warn-text)]">
                <strong>Class imbalance:</strong> {profile.imbalanceWarning}
              </div>
            )}
            {profile.globalWarnings.map((w, i) => (
              <div key={`glob-${i}`} className="rounded-lg border border-[var(--status-warn-border)]/40 bg-[var(--status-warn-bg)] p-3 text-xs text-[var(--status-warn-text)]">
                {w}
              </div>
            ))}
          </div>
        )}

        {/* Optional Gemini Enhancement (OFF by default) */}
        <div className="mt-5 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface-muted)] p-4">
          <label className="flex cursor-pointer items-center gap-2 text-sm font-semibold text-[var(--text-primary)]">
            <input
              type="checkbox"
              checked={geminiEnabled}
              onChange={(e) => setGeminiEnabled(e.target.checked)}
              className="h-4 w-4"
            />
            Optional: Enhance dataset naming with Gemini (BYO free API key, stored in sessionStorage only)
          </label>
          {geminiEnabled && (
            <div className="mt-3 flex flex-col gap-2 sm:flex-row">
              <input
                type="password"
                placeholder="Paste Gemini API key (sessionStorage only)"
                value={geminiKey}
                onChange={(e) => setGeminiKey(e.target.value)}
                className="field-input flex-1"
              />
              <button
                type="button"
                disabled={geminiLoading || !geminiKey.trim()}
                onClick={() => void handleGeminiEnhance()}
                className="btn-secondary shrink-0"
              >
                {geminiLoading ? 'Contacting Gemini...' : 'Enhance with Gemini'}
              </button>
            </div>
          )}
          {geminiNote && (
            <p className="mt-2 text-xs text-[var(--status-info-text)]">
              <strong>Gemini note:</strong> {geminiNote}
            </p>
          )}
          {geminiError && (
            <p className="mt-2 text-xs text-[var(--status-error-text)]">{geminiError}</p>
          )}
        </div>
      </section>

      {/* Column Profiles Table */}
      <section className="surface-card p-5 sm:p-6">
        <h3 className="text-base font-bold text-[var(--text-primary)]">Column Profiles</h3>
        <p className="mt-1 text-xs text-[var(--text-muted)]">
          Click "Drop" or "Keep" to exclude leakage-prone columns or restore auto-dropped columns before preprocessing.
        </p>

        <div className="table-scroll mt-3 rounded-lg border border-[var(--border-subtle)]">
          <table className="min-w-full border-collapse text-left text-xs">
            <thead className="bg-[var(--bg-surface-muted)] text-[var(--text-secondary)]">
              <tr>
                <th className="border-b border-[var(--border-subtle)] px-3 py-2 font-semibold">Column</th>
                <th className="border-b border-[var(--border-subtle)] px-3 py-2 font-semibold">Type</th>
                <th className="border-b border-[var(--border-subtle)] px-3 py-2 font-semibold">Missing</th>
                <th className="border-b border-[var(--border-subtle)] px-3 py-2 font-semibold">Unique</th>
                <th className="border-b border-[var(--border-subtle)] px-3 py-2 font-semibold">Sample / Range</th>
                <th className="border-b border-[var(--border-subtle)] px-3 py-2 font-semibold">Role</th>
              </tr>
            </thead>
            <tbody>
              {profile.columns.map((c) => {
                const isTarget = c.name === profile.selectedTarget;
                const isDropped = profile.droppedColumns.includes(c.name);
                return (
                  <tr key={c.name} className="border-b border-[var(--border-subtle)] last:border-b-0">
                    <td className="whitespace-nowrap px-3 py-2 font-semibold text-[var(--text-primary)]">
                      {c.name}
                    </td>
                    <td className="whitespace-nowrap px-3 py-2">
                      <span className="rounded bg-[var(--bg-surface-muted)] px-2 py-0.5 font-mono text-[11px]">
                        {c.inferredType}
                      </span>
                    </td>
                    <td className="whitespace-nowrap px-3 py-2">
                      {c.nullCount} ({c.nullPct.toFixed(1)}%)
                    </td>
                    <td className="whitespace-nowrap px-3 py-2">{c.uniqueCount}</td>
                    <td className="max-w-[220px] truncate px-3 py-2 text-[var(--text-muted)]">
                      {c.numericMin !== undefined && c.numericMax !== undefined
                        ? `${c.numericMin.toLocaleString()} – ${c.numericMax.toLocaleString()}`
                        : c.sampleValues.join(', ')}
                    </td>
                    <td className="whitespace-nowrap px-3 py-2">
                      {isTarget ? (
                        <span className="rounded bg-[#0066B1] px-2 py-0.5 text-[11px] font-bold text-white">
                          TARGET
                        </span>
                      ) : (
                        <button
                          type="button"
                          onClick={() => onToggleDropColumn(c.name)}
                          className={`rounded border px-2.5 py-1 text-[11px] font-semibold ${
                            isDropped
                              ? 'border-[var(--status-error-border)] bg-[var(--status-error-bg)] text-[var(--status-error-text)]'
                              : 'border-[var(--status-success-border)] bg-[var(--status-success-bg)] text-[var(--status-success-text)]'
                          }`}
                        >
                          {isDropped ? 'Dropped (Keep)' : 'Feature (Drop)'}
                        </button>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        <div className="mt-5 flex flex-col gap-2 sm:flex-row sm:justify-between">
          <button type="button" onClick={onBack} className="btn-secondary w-full sm:w-auto">
            Back to Upload
          </button>
          <button type="button" onClick={onContinue} className="btn-primary w-full sm:w-auto">
            Continue to Prepare Split
          </button>
        </div>
      </section>
    </div>
  );
};
