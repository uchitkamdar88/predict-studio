import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { parseCsvText, parseUploadedFile } from '../../src/data/parser';
import { prepareDataset } from '../../src/data/preprocessor';
import { inferDomainAndName, profileDataset } from '../../src/data/profiler';
import type { PrepareConfig } from '../../src/types';

const FIXTURES = path.resolve(process.cwd(), 'tests', 'fixtures');
const DEFAULT_CFG: PrepareConfig = {
  capOutliers: true,
  addMissingFlags: true,
  useTimeSplit: true,
  testFraction: 0.2,
  seed: 42,
};

function loadFixture(name: string) {
  const buf = fs.readFileSync(path.join(FIXTURES, name));
  return parseUploadedFile({
    name,
    size: buf.byteLength,
    arrayBuffer: async () => buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength),
  });
}

describe('profiler & preprocessor', () => {
  it('infers currency, percent, boolean, dates, negative & huge values', async () => {
    const res = await loadFixture('currency_percent_dates.csv');
    expect(res.kind).toBe('ok');
    if (res.kind !== 'ok') return;
    const prof = profileDataset(res.dataset);
    const byName = Object.fromEntries(prof.columns.map((c) => [c.name, c]));
    expect(byName.order_date.inferredType).toBe('date');
    expect(byName.revenue.inferredType).toBe('currency');
    expect(byName.discount_pct.inferredType).toBe('percent');
    expect(byName.vip.inferredType).toBe('boolean');
    expect(byName.cost.numericMin).toBeLessThan(0);
    expect(prof.timeColumn).toBe('order_date');
  });

  it('infers domains and suggests regression vs classification targets', async () => {
    expect(inferDomainAndName(['sqft', 'bedrooms', 'neighborhood', 'price_inr'], 'homes').domain).toBe('real_estate');
    expect(inferDomainAndName(['model', 'showroom_visitors', 'test_drive_bookings', 'units_sold'], 'cars').domain).toBe('automotive');

    const cls = await loadFixture('classification_binary.csv');
    expect(cls.kind).toBe('ok');
    if (cls.kind === 'ok') {
      const prof = profileDataset(cls.dataset);
      expect(prof.domain).toBe('finance');
      expect(prof.selectedTarget).toBe('approved');
      expect(prof.task).toBe('classification');
    }
  });

  it('flags all-null columns, no-numeric datasets, constant target, and class imbalance', async () => {
    const allNull = await loadFixture('all_null_col.csv');
    if (allNull.kind === 'ok') {
      const p = profileDataset(allNull.dataset);
      expect(p.droppedColumns).toContain('all_empty');
    }

    const noNum = await loadFixture('no_numeric.csv');
    if (noNum.kind === 'ok') {
      const p = profileDataset(noNum.dataset);
      expect(p.globalWarnings.some((w) => w.includes('No numeric columns'))).toBe(true);
    }

    const constTgt = await loadFixture('constant_target.csv');
    if (constTgt.kind === 'ok') {
      const p = profileDataset(constTgt.dataset, 'target');
      expect(p.globalWarnings.some((w) => w.includes('constant'))).toBe(true);
    }

    const imb = await loadFixture('classification_imbalanced.csv');
    if (imb.kind === 'ok') {
      const p = profileDataset(imb.dataset);
      expect(p.imbalanceWarning).toContain('Imbalanced target');
    }
  });

  it('drops rows with missing target and never leaks test statistics into train encoders', async () => {
    const missTgt = await loadFixture('missing_target.csv');
    if (missTgt.kind === 'ok') {
      const prof = profileDataset(missTgt.dataset);
      const prep = prepareDataset(missTgt.dataset, prof, DEFAULT_CFG);
      expect(prep.summary.missingTargetRowsDropped).toBeGreaterThan(0);
    }

    // Leakage test: time-ordered split puts final 20% rows into test.
    // Modifying feature values in the final 20% must NOT alter train-fitted median/mean/std.
    const rowsA = Array.from({ length: 50 }, (_, i) => `${2020 + (i >= 40 ? 5 : 0)},${i < 40 ? 10 + i : 999999},${i * 2}`);
    const rowsB = Array.from({ length: 50 }, (_, i) => `${2020 + (i >= 40 ? 5 : 0)},${i < 40 ? 10 + i : 15},${i * 2}`);
    const dsA = parseCsvText(['year,x,y', ...rowsA].join('\n'), 'a.csv', 100);
    const dsB = parseCsvText(['year,x,y', ...rowsB].join('\n'), 'b.csv', 100);

    const profA = profileDataset(dsA, 'y', 'regression');
    const profB = profileDataset(dsB, 'y', 'regression');
    const prepA = prepareDataset(dsA, profA, { ...DEFAULT_CFG, useTimeSplit: true });
    const prepB = prepareDataset(dsB, profB, { ...DEFAULT_CFG, useTimeSplit: true });

    const encA = prepA.encoders.find((e) => e.column === 'x')!;
    const encB = prepB.encoders.find((e) => e.column === 'x')!;
    expect(encA.median).toBe(encB.median);
    expect(encA.mean).toBe(encB.mean);
    expect(encA.std).toBe(encB.std);
  });
});
