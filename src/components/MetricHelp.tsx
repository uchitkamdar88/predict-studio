import React from 'react';

interface MetricHelpProps {
  label: string;
  explanation: string;
}

export const MetricHelp: React.FC<MetricHelpProps> = ({ label, explanation }) => (
  <span className="inline-flex items-center gap-1">
    <span>{label}</span>
    <button
      type="button"
      title={explanation}
      aria-label={`${label}: ${explanation}`}
      className="inline-flex h-5 w-5 items-center justify-center rounded-full border border-[var(--border-subtle)] bg-[var(--bg-surface-muted)] text-[11px] font-bold text-[var(--text-secondary)]"
    >
      ?
    </button>
  </span>
);
