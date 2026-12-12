import { useEffect, useMemo, useState } from 'react';
import { PrepareStep } from './components/PrepareStep';
import { PredictStep } from './components/PredictStep';
import { StepperHeader } from './components/StepperHeader';
import { TrainStep } from './components/TrainStep';
import { UnderstandStep } from './components/UnderstandStep';
import { UploadStep } from './components/UploadStep';
import { prepareDataset } from './data/preprocessor';
import { profileDataset } from './data/profiler';
import type {
  DatasetProfile,
  PrepareConfig,
  PreparedSplit,
  RawDataset,
  StepId,
  TaskType,
  TrainingRunResult,
} from './types';
import { clearWorkspaceState, loadWorkspaceState, saveWorkspaceState } from './utils/storage';

const DEFAULT_PREPARE_CONFIG: PrepareConfig = {
  capOutliers: true,
  addMissingFlags: true,
  useTimeSplit: true,
  testFraction: 0.2,
  seed: 42,
};

function getInitialTheme(): 'light' | 'dark' {
  const saved = localStorage.getItem('ps_theme');
  if (saved === 'light' || saved === 'dark') return saved;
  if (typeof window !== 'undefined' && window.matchMedia?.('(prefers-color-scheme: dark)').matches) {
    return 'dark';
  }
  return 'light';
}

export function App() {
  const [theme, setTheme] = useState<'light' | 'dark'>(getInitialTheme);
  const [step, setStep] = useState<StepId>(1);
  const [rawDataset, setRawDataset] = useState<RawDataset | null>(null);
  const [profile, setProfile] = useState<DatasetProfile | null>(null);
  const [prepareConfig, setPrepareConfig] = useState<PrepareConfig>(DEFAULT_PREPARE_CONFIG);
  const [trainingResult, setTrainingResult] = useState<TrainingRunResult | null>(null);
  const [hydrated, setHydrated] = useState(false);
  const [toast, setToast] = useState<{ msg: string; tone: 'info' | 'error' } | null>(null);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    localStorage.setItem('ps_theme', theme);
  }, [theme]);

  useEffect(() => {
    let active = true;
    void loadWorkspaceState().then((saved) => {
      if (!active || !saved) {
        setHydrated(true);
        return;
      }
      if (saved.rawDataset) setRawDataset(saved.rawDataset);
      if (saved.profile) setProfile(saved.profile);
      if (saved.prepareConfig) setPrepareConfig(saved.prepareConfig);
      if (saved.trainingResult) setTrainingResult(saved.trainingResult);
      if (saved.step) {
        // Clamp step if training was interrupted before completion
        if (saved.step === 5 && !saved.trainingResult) {
          setStep(saved.profile ? 4 : 1);
        } else {
          setStep(saved.step);
        }
      }
      setHydrated(true);
    });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (!hydrated) return;
    if (step === 1 && !rawDataset) {
      void clearWorkspaceState();
      return;
    }
    void saveWorkspaceState({
      step,
      rawDataset,
      profile,
      prepareConfig,
      trainingResult,
      updatedAt: Date.now(),
    });
  }, [hydrated, step, rawDataset, profile, prepareConfig, trainingResult]);

  const notify = (msg: string, tone: 'info' | 'error' = 'info') => {
    setToast({ msg, tone });
    window.setTimeout(() => {
      setToast((curr) => (curr?.msg === msg ? null : curr));
    }, 4500);
  };

  const { prepared, prepError } = useMemo<{ prepared: PreparedSplit | null; prepError: string | null }>(() => {
    if (!rawDataset || !profile) return { prepared: null, prepError: null };
    try {
      return { prepared: prepareDataset(rawDataset, profile, prepareConfig), prepError: null };
    } catch (err) {
      return { prepared: null, prepError: err instanceof Error ? err.message : String(err) };
    }
  }, [rawDataset, profile, prepareConfig]);

  const maxReachableStep: StepId = useMemo(() => {
    if (!rawDataset || rawDataset.rows.length < 4) return 1;
    if (!profile) return 2;
    if (!prepared || prepError) return 3;
    if (!trainingResult) return 4;
    return 5;
  }, [rawDataset, profile, prepared, prepError, trainingResult]);

  const handleDatasetReady = (ds: RawDataset) => {
    setRawDataset(ds);
    const prof = profileDataset(ds);
    setProfile(prof);
    setTrainingResult(null);
    setPrepareConfig((prev) => ({
      ...prev,
      useTimeSplit: Boolean(prof.timeColumn),
    }));
  };

  const handleUpdateTarget = (target: string, task?: TaskType) => {
    if (!rawDataset) return;
    const nextProf = profileDataset(rawDataset, target, task);
    if (profile) {
      nextProf.suggestedTitle = profile.suggestedTitle;
    }
    setProfile(nextProf);
    setTrainingResult(null);
  };

  const handleToggleDropColumn = (col: string) => {
    if (!profile) return;
    const isDropped = profile.droppedColumns.includes(col);
    const nextDropped = isDropped
      ? profile.droppedColumns.filter((c) => c !== col)
      : [...profile.droppedColumns, col];
    setProfile({ ...profile, droppedColumns: nextDropped });
    setTrainingResult(null);
  };

  const handleReset = () => {
    setStep(1);
    setRawDataset(null);
    setProfile(null);
    setPrepareConfig(DEFAULT_PREPARE_CONFIG);
    setTrainingResult(null);
    void clearWorkspaceState();
    notify('Workspace reset.');
  };

  return (
    <div className="app-shell">
      <StepperHeader
        currentStep={step}
        maxReachableStep={maxReachableStep}
        theme={theme}
        onSelectStep={setStep}
        onToggleTheme={() => setTheme((t) => (t === 'light' ? 'dark' : 'light'))}
        onReset={handleReset}
      />

      {toast && (
        <div
          role="status"
          aria-live="polite"
          className={`fixed bottom-4 right-4 z-50 max-w-sm rounded-xl border px-4 py-3 text-sm font-semibold shadow-lg ${
            toast.tone === 'error'
              ? 'border-[var(--status-error-border)] bg-[var(--status-error-bg)] text-[var(--status-error-text)]'
              : 'border-[var(--status-info-border)] bg-[var(--status-info-bg)] text-[var(--status-info-text)]'
          }`}
        >
          {toast.msg}
        </div>
      )}

      <main className="mx-auto max-w-6xl px-3 py-6 sm:px-6">
        {!hydrated ? (
          <div className="surface-card p-6 text-sm text-[var(--text-muted)]">Restoring workspace...</div>
        ) : (
          <>
            {step === 1 && (
              <UploadStep
                dataset={rawDataset}
                onDatasetReady={handleDatasetReady}
                onContinue={() => setStep(2)}
                onNotify={notify}
              />
            )}

            {step === 2 && profile && (
              <UnderstandStep
                profile={profile}
                isBmwDemo={rawDataset?.isBmwDemo}
                onUpdateTarget={handleUpdateTarget}
                onUpdateTitle={(title) => setProfile({ ...profile, suggestedTitle: title })}
                onUpdateTimeColumn={(timeCol) => {
                  setProfile({ ...profile, timeColumn: timeCol });
                  setPrepareConfig((prev) => ({ ...prev, useTimeSplit: Boolean(timeCol) }));
                  setTrainingResult(null);
                }}
                onToggleDropColumn={handleToggleDropColumn}
                onBack={() => setStep(1)}
                onContinue={() => setStep(3)}
              />
            )}

            {step === 3 && profile && (
              <PrepareStep
                profile={profile}
                config={prepareConfig}
                prepared={prepared}
                errorMsg={prepError}
                onChangeConfig={(next) => {
                  setPrepareConfig(next);
                  setTrainingResult(null);
                }}
                onBack={() => setStep(2)}
                onContinue={() => setStep(4)}
              />
            )}

            {step === 4 && profile && prepared && (
              <TrainStep
                profile={profile}
                prepared={prepared}
                trainingResult={trainingResult}
                theme={theme}
                seed={prepareConfig.seed}
                onTrainingComplete={(res) => setTrainingResult(res)}
                onBack={() => setStep(3)}
                onContinue={() => setStep(5)}
                onNotify={notify}
              />
            )}

            {step === 5 && trainingResult && (
              <PredictStep
                trainingResult={trainingResult}
                onBack={() => setStep(4)}
                onNotify={notify}
              />
            )}
          </>
        )}
      </main>

      <footer className="mx-auto max-w-6xl border-t border-[var(--border-subtle)] px-3 py-6 text-center text-xs text-[var(--text-muted)] sm:px-6">
        PredictStudio · 100% Static Client-Side Machine Learning · Data never leaves your browser · Tree models cannot extrapolate beyond observed training bounds.
      </footer>
    </div>
  );
}

export default App;
