import React from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { TrainedModelEntry } from '../types';

interface ChartsPanelProps {
  bestModel: TrainedModelEntry;
  yTest: number[];
  classLabels?: string[];
  theme: 'light' | 'dark';
}

export const ChartsPanel: React.FC<ChartsPanelProps> = ({
  bestModel,
  yTest,
  classLabels,
  theme,
}) => {
  const axisColor = theme === 'dark' ? '#CBD5E1' : '#334155';
  const gridColor = theme === 'dark' ? 'rgba(148,163,184,0.16)' : 'rgba(15,23,42,0.1)';
  const barColor = theme === 'dark' ? '#38BDF8' : '#0066B1';

  const topImportance = bestModel.featureImportance.slice(0, 8).map((f) => ({
    name: f.feature.length > 16 ? `${f.feature.slice(0, 15)}…` : f.feature,
    pct: Number((f.importance * 100).toFixed(1)),
  }));

  const scatterSample = yTest.slice(0, 300).map((actual, idx) => {
    const pred = bestModel.testPredictions[idx] ?? 0;
    return {
      actual: Number(actual.toFixed(2)),
      predicted: Number(pred.toFixed(2)),
      residual: Number((actual - pred).toFixed(2)),
    };
  });

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
      {/* Feature Importance */}
      <div className="surface-card p-4">
        <h4 className="text-sm font-bold text-[var(--text-primary)]">
          Top Feature Importances ({bestModel.name})
        </h4>
        <p className="mt-0.5 text-xs text-[var(--text-muted)]">
          Relative contribution (%) of top encoded features to model decisions.
        </p>
        <div className="mt-3 h-[260px] w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={[...topImportance].reverse()} layout="vertical" margin={{ left: 10, right: 20, top: 8, bottom: 8 }}>
              <CartesianGrid stroke={gridColor} strokeDasharray="3 3" />
              <XAxis type="number" tick={{ fill: axisColor, fontSize: 11 }} unit="%" />
              <YAxis dataKey="name" type="category" width={110} tick={{ fill: axisColor, fontSize: 11 }} />
              <Tooltip />
              <Bar dataKey="pct" name="Importance (%)" fill={barColor} radius={[0, 4, 4, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Regression Diagnostics or Classification Confusion Matrix */}
      {bestModel.task === 'regression' ? (
        <>
          <div className="surface-card p-4">
            <h4 className="text-sm font-bold text-[var(--text-primary)]">
              Actual vs Predicted ({bestModel.name})
            </h4>
            <p className="mt-0.5 text-xs text-[var(--text-muted)]">
              Points closer to the diagonal indicate stronger test-set accuracy (sample up to 300 points).
            </p>
            <div className="mt-3 h-[260px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <ScatterChart margin={{ left: 4, right: 16, top: 8, bottom: 12 }}>
                  <CartesianGrid stroke={gridColor} strokeDasharray="3 3" />
                  <XAxis type="number" dataKey="actual" name="Actual" tick={{ fill: axisColor, fontSize: 11 }} />
                  <YAxis type="number" dataKey="predicted" name="Predicted" tick={{ fill: axisColor, fontSize: 11 }} />
                  <Tooltip cursor={{ strokeDasharray: '3 3' }} />
                  <Scatter name="Test Rows" data={scatterSample} fill={barColor} fillOpacity={0.65} />
                </ScatterChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="surface-card p-4 lg:col-span-2">
            <h4 className="text-sm font-bold text-[var(--text-primary)]">
              Residuals (Actual &minus; Predicted)
            </h4>
            <p className="mt-0.5 text-xs text-[var(--text-muted)]">
              Errors centered tightly around zero indicate well-calibrated predictions without systematic bias.
            </p>
            <div className="mt-3 h-[240px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <ScatterChart margin={{ left: 4, right: 16, top: 8, bottom: 12 }}>
                  <CartesianGrid stroke={gridColor} strokeDasharray="3 3" />
                  <XAxis type="number" dataKey="predicted" name="Predicted" tick={{ fill: axisColor, fontSize: 11 }} />
                  <YAxis type="number" dataKey="residual" name="Residual" tick={{ fill: axisColor, fontSize: 11 }} />
                  <Tooltip cursor={{ strokeDasharray: '3 3' }} />
                  <Scatter name="Residual" data={scatterSample} fill="#E69F00" fillOpacity={0.7} />
                </ScatterChart>
              </ResponsiveContainer>
            </div>
          </div>
        </>
      ) : (
        <div className="surface-card p-4">
          <h4 className="text-sm font-bold text-[var(--text-primary)]">
            Confusion Matrix ({bestModel.name})
          </h4>
          <p className="mt-0.5 text-xs text-[var(--text-muted)]">
            Rows represent true classes; columns represent predicted classes on the held-out test split.
          </p>
          {bestModel.confusionMatrix && (
            <div className="table-scroll mt-4">
              <table className="min-w-full border-collapse text-center text-xs">
                <thead>
                  <tr>
                    <th className="border border-[var(--border-subtle)] bg-[var(--bg-surface-muted)] px-3 py-2 text-left">
                      True \ Pred
                    </th>
                    {(classLabels ?? bestModel.confusionMatrix.map((_, i) => String(i))).map((lbl) => (
                      <th key={lbl} className="border border-[var(--border-subtle)] bg-[var(--bg-surface-muted)] px-3 py-2 font-bold">
                        {lbl}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {bestModel.confusionMatrix.map((row, rIdx) => {
                    const rowName = classLabels?.[rIdx] ?? String(rIdx);
                    return (
                      <tr key={rowName}>
                        <th className="border border-[var(--border-subtle)] bg-[var(--bg-surface-muted)] px-3 py-2 text-left font-bold">
                          {rowName}
                        </th>
                        {row.map((cell, cIdx) => (
                          <td
                            key={cIdx}
                            className={`border border-[var(--border-subtle)] px-3 py-2 font-semibold ${
                              rIdx === cIdx
                                ? 'bg-[var(--status-success-bg)] text-[var(--status-success-text)]'
                                : 'text-[var(--text-primary)]'
                            }`}
                          >
                            {cell}
                          </td>
                        ))}
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </div>
  );
};

export default ChartsPanel;
