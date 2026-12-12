import React, { Suspense, lazy, useEffect, useRef, useState } from 'react';
import type { DatasetProfile, PreparedSplit, TrainingRunResult } from '../types';
import { MetricHelp } from './MetricHelp';

const LazyChartsPanel = lazy(() => import('./ChartsPanel'));

interface TrainStepProps {
  profile: DatasetProfile;
  prepared: PreparedSplit;
  trainingResult: TrainingRunResult | null;
  theme: 'light' | 'dark';
  seed: number;
  onTrainingComplete: (res: TrainingRunResult) => void;
  onBack: () => void;
  onContinue: () => void;
  onNotify: (msg: string, tone?: 'info' | 'error') => void;
}

export const TrainStep: React.FC<TrainStepProps> = ({
  profile,
  prepared,
  trainingResult,
  theme,
  seed,
  onTrainingComplete,
  onBack,
  onContinue,
  onNotify,
}) => {
  const workerRef = useRef<Worker | null>(null);
  const [running, setRunning] = useState(false);
  const [progressPct, setProgressPct] = useState(0);
  const [progressMsg, setProgressMsg] = useState('Ready to train candidate models inside a Web Worker.');
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    return () => {
      workerRef.current?.terminate();
    };
  }, []);

  const startTraining = () => {
    setErrorMsg(null);
    setRunning(true);
    setProgressPct(4);
    setProgressMsg('Spawning Web Worker...');

    try {
      const worker = new Worker(new URL('../ml/worker.ts', import.meta.url), { type: 'module' });
      workerRef.current = worker;

      worker.onmessage = (ev: MessageEvent) => {
        const msg = ev.data;
        if (msg.type === 'progress') {
          setProgressPct(msg.pct ?? 50);
          setProgressMsg(msg.message ?? 'Training...');
        } else if (msg.type === 'done') {
          setRunning(false);
          setProgressPct(100);
          setProgressMsg(`Training complete in ${(msg.result.totalTimeMs / 1000).toFixed(2)}s.`);
          worker.terminate();
          workerRef.current = null;
          onTrainingComplete(msg.result as TrainingRunResult);
          onNotify('All models trained and evaluated.');
        } else if (msg.type === 'cancelled') {
          setRunning(false);
          setProgressPct(0);
          setProgressMsg('Training cancelled by user.');
          worker.terminate();
          workerRef.current = null;
          onNotify('Training cancelled.');
        } else if (msg.type === 'error') {
          setRunning(false);
          setErrorMsg(msg.error ?? 'Worker encountered an error.');
          worker.terminate();
          workerRef.current = null;
          onNotify('Training failed.', 'error');
        }
      };

      worker.onerror = (err) => {
        setRunning(false);
        setErrorMsg(err.message || 'Web Worker crashed unexpectedly.');
        worker.terminate();
        workerRef.current = null;
      };

      worker.postMessage({ type: 'train', prepared, profile, seed });
    } catch (err) {
      setRunning(false);
      setErrorMsg(err instanceof Error ? err.message : String(err));
    }
  };

  const cancelTraining = () => {
    if (workerRef.current) {
      workerRef.current.postMessage({ type: 'cancel' });
      workerRef.current.terminate();
      workerRef.current = null;
    }
    setRunning(false);
    setProgressPct(0);
    setProgressMsg('Training cancelled. You can restart anytime.');
    onNotify('Training cancelled.');
  };

  const bestModel = trainingResult
    ? trainingResult.models.find((m) => m.key === trainingResult.bestModelKey) ?? trainingResult.models[0]
    : null;

  return (
    <div className="space-y-6">
      <section className="surface-card p-5 sm:p-6">
        <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h2 className="text-lg font-bold text-[var(--text-primary)]">
              4. Train &amp; Benchmark Models ({profile.task})
            </h2>
            <p className="text-sm text-[var(--text-muted)]">
              Runs 5-fold cross-validation and held-out test evaluation in a background Web Worker so the UI stays responsive.
            </p>
          </div>
          <div className="flex flex-col gap-2 sm:flex-row">
            {!running ? (
              <button type="button" onClick={startTraining} className="btn-primary w-full sm:w-auto">
                {trainingResult ? 'Retrain All Models' : 'Start Training'}
              </button>
            ) : (
              <button
                type="button"
                onClick={cancelTraining}
                className="btn-secondary w-full !border-[var(--status-error-border)] !text-[var(--status-error-text)] sm:w-auto"
              >
                Cancel Training
              </button>
            )}
          </div>
        </div>

        {/* Progress Bar */}
        {(running || progressPct > 0) && (
          <div className="mt-4">
            <div className="flex items-center justify-between text-xs font-semibold text-[var(--text-secondary)]">
              <span>{progressMsg}</span>
              <span>{progressPct}%</span>
            </div>
            <div className="mt-1.5 h-2.5 w-full overflow-hidden rounded-full bg-[var(--bg-surface-muted)]">
              <div
                className="h-full rounded-full bg-[#0066B1] transition-all duration-200"
                style={{ width: `${progressPct}%` }}
              />
            </div>
          </div>
        )}

        {errorMsg && (
          <div
            role="alert"
            className="mt-4 rounded-xl border border-[var(--status-error-border)] bg-[var(--status-error-bg)] p-4 text-sm text-[var(--status-error-text)]"
          >
            <strong>Worker error:</strong> {errorMsg}
          </div>
        )}

        {/* Skeleton while running */}
        {running && !trainingResult && (
          <div className="mt-5 grid grid-cols-1 gap-3 sm:grid-cols-3" aria-busy="true">
            <div className="h-24 animate-pulse rounded-xl bg-[var(--bg-surface-muted)]" />
            <div className="h-24 animate-pulse rounded-xl bg-[var(--bg-surface-muted)]" />
            <div className="h-24 animate-pulse rounded-xl bg-[var(--bg-surface-muted)]" />
          </div>
        )}

        {/* Results */}
        {trainingResult && bestModel && (
          <>
            {trainingResult.honestWarnings.length > 0 && (
              <div className="mt-4 space-y-2">
                {trainingResult.honestWarnings.map((w, i) => (
                  <div
                    key={i}
                    className="rounded-xl border border-[var(--status-warn-border)]/60 bg-[var(--status-warn-bg)] p-3 text-xs text-[var(--status-warn-text)]"
                  >
                    <strong>Honest check:</strong> {w}
                  </div>
                ))}
              </div>
            )}

            <div className="mt-4 rounded-xl border border-[var(--status-success-border)]/50 bg-[var(--status-success-bg)] p-4 text-sm text-[var(--status-success-text)]">
              <strong>Auto-selected Best Model: {bestModel.name}</strong> · Finished all{' '}
              {trainingResult.models.length} models in {(trainingResult.totalTimeMs / 1000).toFixed(2)}s.
            </div>

            {/* Leaderboard */}
            <div className="table-scroll mt-5 rounded-lg border border-[var(--border-subtle)]">
              <table className="min-w-full border-collapse text-left text-xs sm:text-sm">
                <thead className="bg-[var(--bg-surface-muted)] text-[var(--text-secondary)]">
                  <tr>
                    <th className="border-b border-[var(--border-subtle)] px-3 py-2.5 font-semibold">Model</th>
                    {trainingResult.task === 'regression' ? (
                      <>
                        <th className="border-b border-[var(--border-subtle)] px-3 py-2.5 font-semibold">
                          <MetricHelp label="CV R²" explanation="5-fold cross-validated R² on training split (1.0 is perfect)." />
                        </th>
                        <th className="border-b border-[var(--border-subtle)] px-3 py-2.5 font-semibold">
                          <MetricHelp label="Test R²" explanation="Fraction of target variance explained on unseen test rows." />
                        </th>
                        <th className="border-b border-[var(--border-subtle)] px-3 py-2.5 font-semibold">
                          <MetricHelp label="MAE" explanation="Mean Absolute Error in target units (lower is better)." />
                        </th>
                        <th className="border-b border-[var(--border-subtle)] px-3 py-2.5 font-semibold">
                          <MetricHelp label="RMSE" explanation="Root Mean Squared Error; penalizes larger mistakes (lower is better)." />
                        </th>
                        <th className="border-b border-[var(--border-subtle)] px-3 py-2.5 font-semibold">
                          <MetricHelp label="Baseline MAE" explanation="Error of always predicting the training mean." />
                        </th>
                      </>
                    ) : (
                      <>
                        <th className="border-b border-[var(--border-subtle)] px-3 py-2.5 font-semibold">
                          <MetricHelp label="CV Acc" explanation="5-fold cross-validated accuracy on training split." />
                        </th>
                        <th className="border-b border-[var(--border-subtle)] px-3 py-2.5 font-semibold">
                          <MetricHelp label="Accuracy" explanation="Share of test predictions matching the true class." />
                        </th>
                        <th className="border-b border-[var(--border-subtle)] px-3 py-2.5 font-semibold">
                          <MetricHelp label="Macro-F1" explanation="Balanced average of precision and recall across all classes." />
                        </th>
                        <th className="border-b border-[var(--border-subtle)] px-3 py-2.5 font-semibold">
                          <MetricHelp label="ROC-AUC" explanation="Ranking quality across probability thresholds (1.0 is perfect)." />
                        </th>
                        <th className="border-b border-[var(--border-subtle)] px-3 py-2.5 font-semibold">
                          <MetricHelp label="Baseline Acc" explanation="Accuracy of always guessing the most common class." />
                        </th>
                      </>
                    )}
                    <th className="border-b border-[var(--border-subtle)] px-3 py-2.5 font-semibold">Time</th>
                  </tr>
                </thead>
                <tbody>
                  {trainingResult.models.map((m) => {
                    const isBest = m.key === trainingResult.bestModelKey;
                    return (
                      <tr
                        key={m.key}
                        className={`border-b border-[var(--border-subtle)] last:border-b-0 ${
                          isBest ? 'bg-[var(--status-info-bg)] font-semibold' : ''
                        }`}
                      >
                        <td className="whitespace-nowrap px-3 py-2.5">
                          {m.name} {isBest && <span className="ml-1 text-[11px] font-bold text-[#0066B1]">[BEST]</span>}
                        </td>
                        {trainingResult.task === 'regression' ? (
                          <>
                            <td className="whitespace-nowrap px-3 py-2.5">
                              {m.cvScoreMean.toFixed(4)} (±{m.cvScoreStd.toFixed(3)})
                            </td>
                            <td className="whitespace-nowrap px-3 py-2.5">{(m.testMetrics.r2 ?? 0).toFixed(4)}</td>
                            <td className="whitespace-nowrap px-3 py-2.5">{(m.testMetrics.mae ?? 0).toFixed(2)}</td>
                            <td className="whitespace-nowrap px-3 py-2.5">{(m.testMetrics.rmse ?? 0).toFixed(2)}</td>
                            <td className="whitespace-nowrap px-3 py-2.5 text-[var(--text-muted)]">
                              {(m.testMetrics.baselineMae ?? 0).toFixed(2)}
                            </td>
                          </>
                        ) : (
                          <>
                            <td className="whitespace-nowrap px-3 py-2.5">{(m.cvScoreMean * 100).toFixed(1)}%</td>
                            <td className="whitespace-nowrap px-3 py-2.5">
                              {((m.testMetrics.accuracy ?? 0) * 100).toFixed(1)}%
                            </td>
                            <td className="whitespace-nowrap px-3 py-2.5">{(m.testMetrics.f1 ?? 0).toFixed(4)}</td>
                            <td className="whitespace-nowrap px-3 py-2.5">{(m.testMetrics.rocAuc ?? 0).toFixed(4)}</td>
                            <td className="whitespace-nowrap px-3 py-2.5 text-[var(--text-muted)]">
                              {((m.testMetrics.baselineAccuracy ?? 0) * 100).toFixed(1)}%
                            </td>
                          </>
                        )}
                        <td className="whitespace-nowrap px-3 py-2.5 text-[var(--text-muted)]">{m.trainTimeMs} ms</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </>
        )}

        <div className="mt-6 flex flex-col gap-2 sm:flex-row sm:justify-between">
          <button type="button" onClick={onBack} disabled={running} className="btn-secondary w-full sm:w-auto">
            Back to Prepare
          </button>
          <button
            type="button"
            disabled={!trainingResult || running}
            onClick={onContinue}
            className="btn-primary w-full sm:w-auto"
          >
            Continue to Predict &amp; Export
          </button>
        </div>
      </section>

      {trainingResult && bestModel && (
        <Suspense
          fallback={
            <div className="surface-card p-6 text-sm text-[var(--text-muted)]">Loading diagnostic charts...</div>
          }
        >
          <LazyChartsPanel
            bestModel={bestModel}
            yTest={trainingResult.yTest}
            classLabels={trainingResult.classLabels}
            theme={theme}
          />
        </Suspense>
      )}
    </div>
  );
};
