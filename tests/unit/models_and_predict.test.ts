import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { parseCsvText } from '../../src/data/parser';
import { prepareDataset } from '../../src/data/preprocessor';
import { profileDataset } from '../../src/data/profiler';
import {
  computeAccuracy,
  computeMacroF1,
  computeMae,
  computeR2,
  computeRmse,
  computeRocAuc,
} from '../../src/ml/metrics';
import { predictWithSerializedModel } from '../../src/ml/models';
import { predictSingleRecord, validateAndPredictBulk } from '../../src/ml/predict';
import { trainAllModels } from '../../src/ml/trainer';
import { createRng } from '../../src/utils/rng';

describe('ML metrics, models, and inference', () => {
  it('computes regression & classification metrics accurately', () => {
    expect(computeR2([10, 20, 30], [10, 20, 30])).toBeCloseTo(1, 5);
    expect(computeMae([10, 20], [12, 18])).toBeCloseTo(2, 5);
    expect(computeRmse([10, 20], [13, 24])).toBeCloseTo(Math.sqrt((9 + 16) / 2), 5);
    expect(computeAccuracy([0, 1, 1, 0], [0, 1, 0, 0])).toBeCloseTo(0.75, 5);
    expect(computeMacroF1([0, 1, 1, 0], [0, 1, 1, 0], 2)).toBeCloseTo(1, 5);
    expect(computeRocAuc([0, 0, 1, 1], [[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.1, 0.9]], 2)).toBeCloseTo(1, 5);
  });

  it('achieves R² > 0.95 on synthetic y = 3x + 5 + noise across regression models', () => {
    const rng = createRng(77);
    const lines = ['x,cat,y'];
    for (let i = 0; i < 240; i++) {
      const x = 1 + rng() * 100;
      const cat = i % 2 === 0 ? 'Alpha' : 'Beta';
      const y = 3 * x + 5 + (rng() - 0.5) * 4;
      lines.push(`${x.toFixed(2)},${cat},${y.toFixed(2)}`);
    }
    const ds = parseCsvText(lines.join('\n'), 'synth_reg.csv', 1000);
    const prof = profileDataset(ds, 'y', 'regression');
    const prep = prepareDataset(ds, prof, {
      capOutliers: false,
      addMissingFlags: true,
      useTimeSplit: false,
      testFraction: 0.2,
      seed: 42,
    });
    const res = trainAllModels(prep, prof, 42);
    const linear = res.models.find((m) => m.key === 'linear')!;
    const ridge = res.models.find((m) => m.key === 'ridge')!;
    const rf = res.models.find((m) => m.key === 'random_forest')!;
    const gb = res.models.find((m) => m.key === 'gradient_boosting')!;
    const knn = res.models.find((m) => m.key === 'knn')!;

    expect(linear.testMetrics.r2!).toBeGreaterThan(0.95);
    expect(ridge.testMetrics.r2!).toBeGreaterThan(0.95);
    expect(rf.testMetrics.r2!).toBeGreaterThan(0.95);
    expect(gb.testMetrics.r2!).toBeGreaterThan(0.95);
    expect(knn.testMetrics.r2!).toBeGreaterThan(0.95);

    // JSON export -> import roundtrip gives identical prediction
    const jsonRoundtrip = JSON.parse(JSON.stringify(gb.serialized));
    const p1 = predictWithSerializedModel(gb.serialized, prep.XTest.slice(0, 5));
    const p2 = predictWithSerializedModel(jsonRoundtrip, prep.XTest.slice(0, 5));
    expect(p1.predictions).toEqual(p2.predictions);

    // Unseen category & out-of-range warnings at prediction
    const single = predictSingleRecord(gb, res.encoders, res.rawFeatureRanges, {
      x: 500,
      cat: 'UnseenBrand',
    });
    expect(typeof single.value).toBe('number');
    expect(single.lowBound!).toBeLessThanOrEqual(single.highBound!);
    expect(single.outOfRangeWarnings.length).toBeGreaterThan(0);
    expect(single.unseenCategoryWarnings.length).toBeGreaterThan(0);

    // Bad bulk CSV fails validation cleanly
    const bad = validateAndPredictBulk(
      [{ wrong_col: 'abc' }],
      ['wrong_col'],
      gb,
      res.encoders,
    );
    expect(bad.valid).toBe(false);
    expect(bad.errors.length).toBeGreaterThan(0);
  });

  it('achieves strong accuracy & ROC-AUC on synthetic classification dataset', () => {
    const csv = fs.readFileSync(path.resolve(process.cwd(), 'tests/fixtures/classification_binary.csv'), 'utf8');
    const ds = parseCsvText(csv, 'classification_binary.csv', csv.length);
    const prof = profileDataset(ds, 'approved', 'classification');
    const prep = prepareDataset(ds, prof, {
      capOutliers: true,
      addMissingFlags: true,
      useTimeSplit: false,
      testFraction: 0.2,
      seed: 42,
    });
    const res = trainAllModels(prep, prof, 42);
    const best = res.models.find((m) => m.key === res.bestModelKey)!;
    expect(best.testMetrics.accuracy!).toBeGreaterThan(0.8);
    expect(best.testMetrics.rocAuc!).toBeGreaterThan(0.8);
  });
});
