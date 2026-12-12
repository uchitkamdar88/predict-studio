import React from 'react';
import type { StepId } from '../types';

const STEPS: { id: StepId; label: string; shortLabel: string }[] = [
  { id: 1, label: 'Upload Data', shortLabel: 'Upload' },
  { id: 2, label: 'Understand Schema', shortLabel: 'Understand' },
  { id: 3, label: 'Prepare Split', shortLabel: 'Prepare' },
  { id: 4, label: 'Train Models', shortLabel: 'Train' },
  { id: 5, label: 'Predict & Export', shortLabel: 'Predict' },
];

interface StepperHeaderProps {
  currentStep: StepId;
  maxReachableStep: StepId;
  theme: 'light' | 'dark';
  onSelectStep: (step: StepId) => void;
  onToggleTheme: () => void;
  onReset: () => void;
}

export const StepperHeader: React.FC<StepperHeaderProps> = ({
  currentStep,
  maxReachableStep,
  theme,
  onSelectStep,
  onToggleTheme,
  onReset,
}) => {
  const activeStep = STEPS.find((s) => s.id === currentStep) ?? STEPS[0];
  const progressPct = (currentStep / STEPS.length) * 100;

  return (
    <header className="sticky top-0 z-30 border-b border-[var(--border-subtle)] bg-[var(--bg-surface)]/95 backdrop-blur">
      <div className="mx-auto max-w-6xl px-3 py-3 sm:px-6">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-3">
            <svg width="28" height="28" viewBox="0 0 64 64" aria-hidden="true">
              <rect width="64" height="64" rx="14" fill="#09121F" />
              <path d="M16 44 L26 26 L36 34 L48 16" fill="none" stroke="#38BDF8" strokeWidth="5" strokeLinecap="round" strokeLinejoin="round" />
              <circle cx="48" cy="16" r="4" fill="#FFFFFF" />
            </svg>
            <div>
              <span className="text-base font-extrabold tracking-tight text-[var(--text-primary)] sm:text-lg">
                PredictStudio
              </span>
              <span className="ml-2 hidden rounded-full border border-[var(--border-subtle)] bg-[var(--bg-surface-muted)] px-2.5 py-0.5 text-xs font-semibold text-[var(--text-secondary)] sm:inline-block">
                100% Client-Side
              </span>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={onToggleTheme}
              aria-label={`Switch to ${theme === 'light' ? 'dark' : 'light'} theme`}
              className="btn-secondary !min-h-[44px] !px-3 !py-1.5 text-xs sm:text-sm"
            >
              {theme === 'light' ? 'Dark Mode' : 'Light Mode'}
            </button>
            <button
              type="button"
              onClick={onReset}
              className="btn-secondary !min-h-[44px] !px-3 !py-1.5 text-xs sm:text-sm"
            >
              Reset
            </button>
          </div>
        </div>

        {/* Desktop 5-Step Bar */}
        <nav aria-label="Workflow steps" className="mt-3 hidden md:grid md:grid-cols-5 md:gap-2">
          {STEPS.map((s) => {
            const isCurrent = s.id === currentStep;
            const isAllowed = s.id <= maxReachableStep;
            const isDone = s.id < currentStep;
            return (
              <button
                key={s.id}
                type="button"
                disabled={!isAllowed}
                onClick={() => isAllowed && onSelectStep(s.id)}
                aria-current={isCurrent ? 'step' : undefined}
                className={`flex min-h-[44px] items-center gap-2 rounded-lg border px-3 py-2 text-left text-sm font-semibold transition ${
                  isCurrent
                    ? 'border-[#0066B1] bg-[#0066B1] text-white'
                    : isDone
                      ? 'border-[var(--status-success-border)] bg-[var(--status-success-bg)] text-[var(--status-success-text)]'
                      : isAllowed
                        ? 'border-[var(--border-subtle)] bg-[var(--bg-surface)] text-[var(--text-primary)] hover:bg-[var(--bg-surface-muted)]'
                        : 'cursor-not-allowed border-[var(--border-subtle)] bg-[var(--bg-surface-muted)] text-[var(--text-muted)] opacity-60'
                }`}
              >
                <span
                  className={`inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-full text-xs font-bold ${
                    isCurrent
                      ? 'bg-white/20 text-white'
                      : isDone
                        ? 'bg-[#16A34A] text-white'
                        : 'bg-[var(--bg-surface-muted)] text-[var(--text-secondary)]'
                  }`}
                >
                  {s.id}
                </span>
                <span className="truncate">{s.label}</span>
              </button>
            );
          })}
        </nav>

        {/* Mobile Compact Progress Bar */}
        <div className="mt-3 md:hidden" aria-label="Mobile workflow progress">
          <div className="flex items-center justify-between text-xs font-semibold text-[var(--text-secondary)]">
            <span>
              Step {currentStep} of {STEPS.length}: {activeStep.label}
            </span>
            <span>{Math.round(progressPct)}%</span>
          </div>
          <div className="mt-1.5 h-2 w-full overflow-hidden rounded-full bg-[var(--bg-surface-muted)]">
            <div
              className="h-full rounded-full bg-[#0066B1] transition-all"
              style={{ width: `${progressPct}%` }}
            />
          </div>
        </div>
      </div>
    </header>
  );
};
