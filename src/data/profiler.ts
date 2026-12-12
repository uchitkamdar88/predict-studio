import type {
  ColumnProfile,
  DatasetProfile,
  InferredColumnType,
  RawDataset,
  TargetSuggestion,
  TaskType,
} from '../types';

const MISSING_TOKENS = new Set(['', 'na', 'n/a', 'null', 'none', 'nan', '?', '-', '*', 'undefined']);

export function isMissingValue(val: unknown): boolean {
  if (val === null || val === undefined) return true;
  if (typeof val === 'number') return !Number.isFinite(val);
  const s = String(val).trim().toLowerCase();
  return MISSING_TOKENS.has(s);
}

export function parseNumericValue(val: unknown): number | null {
  if (val === null || val === undefined) return null;
  if (typeof val === 'number') return Number.isFinite(val) ? val : null;
  let s = String(val).trim();
  if (!s || MISSING_TOKENS.has(s.toLowerCase())) return null;

  // Accounting negatives: (1,200) -> -1200
  let negative = false;
  if (s.startsWith('(') && s.endsWith(')')) {
    negative = true;
    s = s.slice(1, -1).trim();
  }

  // Strip common currency symbols, commas, spaces, and trailing %
  s = s.replace(/[₹$€£¥,\s]/g, '').replace(/%$/, '');
  if (!s || !/^[+-]?(\d+(\.\d+)?|\.\d+)([eE][+-]?\d+)?$/.test(s)) {
    return null;
  }
  const num = Number(s);
  if (!Number.isFinite(num)) return null;
  return negative ? -num : num;
}

export function parseBooleanValue(val: unknown): boolean | null {
  if (typeof val === 'boolean') return val;
  if (val === null || val === undefined) return null;
  const s = String(val).trim().toLowerCase();
  if (s === 'true' || s === 'yes' || s === 'y' || s === '1' || s === 'on') return true;
  if (s === 'false' || s === 'no' || s === 'n' || s === '0' || s === 'off') return false;
  return null;
}

export function parseDateTimestamp(val: unknown, columnNameHint = ''): number | null {
  if (val === null || val === undefined) return null;
  if (val instanceof Date && Number.isFinite(val.getTime())) return val.getTime();
  const s = String(val).trim();
  if (!s || MISSING_TOKENS.has(s.toLowerCase())) return null;

  // Avoid misclassifying pure numbers as dates unless explicitly formatted
  if (/^[+-]?\d+(\.\d+)?$/.test(s)) {
    return null;
  }

  // DD/MM/YYYY or DD-MM-YYYY
  const dmy = /^(\d{1,2})[/-](\d{1,2})[/-](\d{4})$/.exec(s);
  if (dmy) {
    const a = Number(dmy[1]);
    const b = Number(dmy[2]);
    const y = Number(dmy[3]);
    const month = a > 12 ? b : b > 12 ? a : b;
    const day = a > 12 ? a : b > 12 ? b : a;
    const ts = Date.UTC(y, month - 1, day);
    return Number.isFinite(ts) ? ts : null;
  }

  // Must look date-like (ISO, slash, dash, or month word)
  if (!/(\d{4}[-/]\d{1,2}[-/]\d{1,2})|([a-zA-Z]{3,9}\s+\d{1,2},?\s+\d{4})/.test(s) && !/date|time/i.test(columnNameHint)) {
    return null;
  }

  const parsed = Date.parse(s);
  return Number.isFinite(parsed) ? parsed : null;
}

function pearsonCorrelation(xs: number[], ys: number[]): number {
  const n = xs.length;
  if (n < 5) return 0;
  let sumX = 0;
  let sumY = 0;
  for (let i = 0; i < n; i++) {
    sumX += xs[i];
    sumY += ys[i];
  }
  const meanX = sumX / n;
  const meanY = sumY / n;
  let num = 0;
  let denX = 0;
  let denY = 0;
  for (let i = 0; i < n; i++) {
    const dx = xs[i] - meanX;
    const dy = ys[i] - meanY;
    num += dx * dy;
    denX += dx * dx;
    denY += dy * dy;
  }
  const denom = Math.sqrt(denX * denY);
  return denom > 1e-12 ? num / denom : 0;
}

const DOMAIN_ONTOLOGY: { domain: string; title: string; keywords: string[] }[] = [
  {
    domain: 'automotive',
    title: 'Automotive Dealership & Sales Dataset',
    keywords: ['bmw', 'car', 'vehicle', 'showroom', 'test_drive', 'mileage', 'horsepower', 'vin', 'dealer', 'model'],
  },
  {
    domain: 'real_estate',
    title: 'Real Estate Property Valuation Dataset',
    keywords: ['sqft', 'bedroom', 'bathroom', 'neighborhood', 'property', 'house', 'garage', 'listing', 'rent'],
  },
  {
    domain: 'retail_sales',
    title: 'Retail & Hospitality Sales Dataset',
    keywords: ['revenue', 'branch', 'cuisine', 'footfall', 'ticket', 'store', 'sku', 'product', 'discount', 'sales', 'units_sold'],
  },
  {
    domain: 'finance',
    title: 'Credit & Financial Risk Dataset',
    keywords: ['credit', 'loan', 'debt', 'income', 'approved', 'default', 'fraud', 'balance', 'transaction'],
  },
  {
    domain: 'hr',
    title: 'Workforce & HR Analytics Dataset',
    keywords: ['employee', 'attrition', 'tenure', 'salary', 'department', 'promotion', 'hr'],
  },
  {
    domain: 'healthcare',
    title: 'Clinical & Healthcare Outcomes Dataset',
    keywords: ['patient', 'diagnosis', 'bmi', 'glucose', 'blood', 'hospital', 'treatment', 'heart'],
  },
  {
    domain: 'education',
    title: 'Student Performance & Education Dataset',
    keywords: ['student', 'gpa', 'grade', 'exam', 'attendance', 'course', 'school'],
  },
];

export function inferDomainAndName(
  columns: string[],
  rawName: string,
): { domain: string; suggestedTitle: string } {
  const joined = columns.map((c) => c.toLowerCase()).join(' ');
  let bestDomain = 'generic';
  let bestTitle = rawName ? `${rawName.replace(/[_-]+/g, ' ')} Dataset` : 'Tabular Prediction Dataset';
  let bestHits = 0;

  for (const entry of DOMAIN_ONTOLOGY) {
    let hits = 0;
    for (const kw of entry.keywords) {
      if (joined.includes(kw)) hits++;
    }
    if (hits > bestHits) {
      bestHits = hits;
      bestDomain = entry.domain;
      bestTitle = entry.title;
    }
  }

  return { domain: bestDomain, suggestedTitle: bestTitle };
}

function inferColumnProfile(colName: string, rows: Record<string, unknown>[]): ColumnProfile {
  const rawVals = rows.map((r) => r[colName]);
  const nonNull = rawVals.filter((v) => !isMissingValue(v));
  const nonNullCount = nonNull.length;
  const nullCount = rows.length - nonNullCount;
  const nullPct = rows.length > 0 ? (nullCount / rows.length) * 100 : 0;

  const stringVals = nonNull.map((v) => String(v).trim());
  const freqMap = new Map<string, number>();
  for (const s of stringVals) {
    freqMap.set(s, (freqMap.get(s) ?? 0) + 1);
  }
  const uniqueCount = freqMap.size;
  const sortedCats = Array.from(freqMap.entries())
    .sort((a, b) => b[1] - a[1])
    .map(([k]) => k);
  const modeValue = sortedCats[0];
  const sampleValues = stringVals.slice(0, 4);
  const warnings: string[] = [];

  if (nonNullCount === 0) {
    warnings.push('Column is 100% empty and will be dropped.');
    return {
      name: colName,
      inferredType: 'all_null',
      nonNullCount,
      nullCount,
      nullPct,
      uniqueCount: 0,
      sampleValues: [],
      warnings,
    };
  }

  if (uniqueCount <= 1) {
    warnings.push('Constant column (only 1 unique value) — carries zero predictive signal.');
    return {
      name: colName,
      inferredType: 'constant',
      nonNullCount,
      nullCount,
      nullPct,
      uniqueCount,
      sampleValues,
      modeValue,
      warnings,
    };
  }

  // Check ID columns by name or strict 100% uniqueness of identifier-like strings
  const idNamePattern = /(^|_)(id|uuid|guid|record_id|property_id|batch_id|order_id|customer_id|row_id|index)$|^id$/i;
  const parsedDates = nonNull.map((v) => parseDateTimestamp(v, colName));
  const dateRatio = parsedDates.filter((d) => d !== null).length / nonNullCount;

  const parsedBools = nonNull.map((v) => parseBooleanValue(v));
  const boolRatio = parsedBools.filter((b) => b !== null).length / nonNullCount;

  const parsedNums = nonNull.map((v) => parseNumericValue(v));
  const validNums = parsedNums.filter((n): n is number => n !== null);
  const numRatio = validNums.length / nonNullCount;

  const hasCurrencySymbol = stringVals.filter((s) => /[₹$€£¥]/.test(s)).length / nonNullCount >= 0.25;
  const hasPercentSymbol = stringVals.filter((s) => s.endsWith('%')).length / nonNullCount >= 0.25;

  let inferredType: InferredColumnType = 'categorical';

  if (idNamePattern.test(colName) && uniqueCount >= nonNullCount * 0.85) {
    inferredType = 'id';
    warnings.push('Identifier column detected — automatically excluded from features.');
  } else if (dateRatio >= 0.8) {
    inferredType = 'date';
  } else if (boolRatio === 1 && uniqueCount === 2) {
    inferredType = 'boolean';
  } else if (numRatio >= 0.85) {
    if (hasCurrencySymbol) {
      inferredType = 'currency';
    } else if (hasPercentSymbol) {
      inferredType = 'percent';
    } else {
      inferredType = 'numeric';
    }
    if (numRatio < 1) {
      warnings.push(`Mixed values detected (${Math.round((1 - numRatio) * 100)}% non-numeric); non-numeric entries will be imputed.`);
    }
  } else {
    const avgLen = stringVals.reduce((acc, s) => acc + s.length, 0) / nonNullCount;
    if (uniqueCount > 50 && (uniqueCount / nonNullCount > 0.7 || avgLen > 24)) {
      inferredType = 'text';
      warnings.push('High-cardinality free text column.');
    } else {
      inferredType = 'categorical';
      if (uniqueCount > 20) {
        warnings.push(`High cardinality (${uniqueCount} unique categories) — will use frequency/target encoding.`);
      }
    }
  }

  if (nullPct > 5) {
    warnings.push(`${nullPct.toFixed(1)}% missing values — missingness indicator flag will be added.`);
  }

  let numericMin: number | undefined;
  let numericMax: number | undefined;
  let numericMean: number | undefined;
  let numericMedian: number | undefined;

  if (validNums.length > 0 && (inferredType === 'numeric' || inferredType === 'currency' || inferredType === 'percent')) {
    const sorted = [...validNums].sort((a, b) => a - b);
    numericMin = sorted[0];
    numericMax = sorted[sorted.length - 1];
    numericMean = validNums.reduce((a, b) => a + b, 0) / validNums.length;
    numericMedian = sorted[Math.floor(sorted.length / 2)];
  }

  return {
    name: colName,
    inferredType,
    nonNullCount,
    nullCount,
    nullPct,
    uniqueCount,
    sampleValues,
    numericMin,
    numericMax,
    numericMean,
    numericMedian,
    modeValue,
    topCategories: sortedCats.slice(0, 15),
    warnings,
  };
}

export function profileDataset(dataset: RawDataset, overrideTarget?: string, overrideTask?: TaskType): DatasetProfile {
  const columns = dataset.columns.map((col) => inferColumnProfile(col, dataset.rows));
  const { domain, suggestedTitle } = inferDomainAndName(dataset.columns, dataset.name);

  // Detect candidate time column
  const dateCol = columns.find((c) => c.inferredType === 'date');
  const yearCol = columns.find(
    (c) =>
      c.inferredType === 'numeric' &&
      /^(year|yr|model_year|year_listed)$/i.test(c.name) &&
      (c.numericMin ?? 0) >= 1900 &&
      (c.numericMax ?? 0) <= 2100,
  );
  const timeColumn = dateCol?.name ?? yearCol?.name ?? null;

  // Score candidate target columns
  const targetKeywords =
    /^(units_sold|price|price_inr|daily_revenue_inr|revenue|sales|target|label|outcome|approved|attrition|churn|default|diagnosis|score|amount|profit|y)$/i;
  const softTargetKeywords = /(price|sales|revenue|units|target|label|approved|attrition|churn|outcome|score|amount|profit)/i;

  const suggestions: TargetSuggestion[] = [];
  for (let idx = 0; idx < columns.length; idx++) {
    const col = columns[idx];
    if (col.inferredType === 'id' || col.inferredType === 'constant' || col.inferredType === 'all_null' || col.inferredType === 'date' || col.inferredType === 'text') {
      continue;
    }
    if (col.name === timeColumn && columns.length > 2) {
      continue;
    }

    let task: TaskType = 'regression';
    if (col.inferredType === 'boolean' || col.inferredType === 'categorical') {
      if (col.uniqueCount < 2 || col.uniqueCount > 15) continue;
      task = 'classification';
    } else if ((col.inferredType === 'numeric' || col.inferredType === 'currency') && col.uniqueCount === 2) {
      task = 'classification';
    }

    let score = 0;
    const reasons: string[] = [];

    if (idx === columns.length - 1) {
      score += 30;
      reasons.push('last column in table');
    }
    if (targetKeywords.test(col.name)) {
      score += 45;
      reasons.push('strong target column name');
    } else if (softTargetKeywords.test(col.name)) {
      score += 25;
      reasons.push('domain outcome keyword');
    }
    if (col.inferredType === 'currency' || col.inferredType === 'numeric') {
      score += 12;
      reasons.push('continuous numeric measure');
    } else if (col.inferredType === 'boolean') {
      score += 15;
      reasons.push('binary outcome');
    } else if (col.inferredType === 'categorical') {
      score += 10;
      reasons.push(`${col.uniqueCount} discrete classes`);
    }
    if (col.nullPct > 20) {
      score -= 15;
      reasons.push('high missingness');
    }

    suggestions.push({ column: col.name, task, score, reasons });
  }

  suggestions.sort((a, b) => b.score - a.score);

  const fallbackTarget =
    suggestions[0]?.column ??
    columns.find((c) => c.inferredType !== 'all_null' && c.inferredType !== 'constant')?.name ??
    columns[columns.length - 1].name;

  const selectedTarget =
    overrideTarget && columns.some((c) => c.name === overrideTarget) ? overrideTarget : fallbackTarget;

  const targetColProfile = columns.find((c) => c.name === selectedTarget)!;
  const inferredTask: TaskType =
    suggestions.find((s) => s.column === selectedTarget)?.task ??
    (targetColProfile.inferredType === 'categorical' || targetColProfile.inferredType === 'boolean'
      ? 'classification'
      : 'regression');
  const task: TaskType = overrideTask ?? inferredTask;

  // Leakage & target correlation check
  const leakageWarnings: string[] = [];
  if (task === 'regression') {
    const targetNums = dataset.rows.map((r) => parseNumericValue(r[selectedTarget]));
    for (const col of columns) {
      if (col.name === selectedTarget) continue;
      if (col.inferredType !== 'numeric' && col.inferredType !== 'currency' && col.inferredType !== 'percent') {
        continue;
      }
      const xs: number[] = [];
      const ys: number[] = [];
      for (let i = 0; i < dataset.rows.length; i++) {
        const xv = parseNumericValue(dataset.rows[i][col.name]);
        const yv = targetNums[i];
        if (xv !== null && yv !== null) {
          xs.push(xv);
          ys.push(yv);
        }
      }
      const r = pearsonCorrelation(xs, ys);
      col.correlationWithTarget = r;
      if (Math.abs(r) >= 0.985 && xs.length >= 15) {
        leakageWarnings.push(
          `Column "${col.name}" has |r| = ${Math.abs(r).toFixed(3)} with target "${selectedTarget}" — verify it is not data leakage.`,
        );
      }
    }
  }

  // Class imbalance check
  let imbalanceWarning: string | null = null;
  if (task === 'classification') {
    const counts = new Map<string, number>();
    for (const row of dataset.rows) {
      const val = row[selectedTarget];
      if (!isMissingValue(val)) {
        const s = String(val).trim();
        counts.set(s, (counts.get(s) ?? 0) + 1);
      }
    }
    const sortedCounts = Array.from(counts.entries()).sort((a, b) => b[1] - a[1]);
    const total = sortedCounts.reduce((acc, [, n]) => acc + n, 0);
    if (sortedCounts.length >= 2 && total > 0) {
      const majShare = sortedCounts[0][1] / total;
      const minCount = sortedCounts[sortedCounts.length - 1][1];
      if (majShare >= 0.8) {
        imbalanceWarning = `Imbalanced target: "${sortedCounts[0][0]}" accounts for ${(majShare * 100).toFixed(1)}% of rows (minority class "${sortedCounts[sortedCounts.length - 1][0]}" has ${minCount} rows).`;
      }
    }
  }

  const droppedColumns = columns
    .filter(
      (c) =>
        c.name !== selectedTarget &&
        (c.inferredType === 'id' || c.inferredType === 'constant' || c.inferredType === 'all_null' || c.inferredType === 'text'),
    )
    .map((c) => c.name);

  const globalWarnings = [...dataset.warnings];
  if (columns.every((c) => c.inferredType !== 'numeric' && c.inferredType !== 'currency' && c.inferredType !== 'percent')) {
    globalWarnings.push('No numeric columns detected — models will rely exclusively on encoded categories.');
  }
  if (targetColProfile.inferredType === 'constant') {
    globalWarnings.push(`Target "${selectedTarget}" is constant (zero variance). Predictions will be trivial.`);
  }
  if (targetColProfile.nullCount > 0) {
    globalWarnings.push(`Target "${selectedTarget}" has ${targetColProfile.nullCount} missing value(s); those rows will be dropped before training.`);
  }

  return {
    domain,
    suggestedTitle,
    rowCount: dataset.rows.length,
    colCount: dataset.columns.length,
    columns,
    targetSuggestions: suggestions,
    selectedTarget,
    task,
    timeColumn,
    droppedColumns,
    leakageWarnings,
    imbalanceWarning,
    globalWarnings,
  };
}

export async function enhanceProfileWithGemini(
  profile: DatasetProfile,
  apiKey: string,
): Promise<{ title?: string; note?: string }> {
  const key = apiKey.trim();
  if (!key) {
    throw new Error('Gemini API key is empty.');
  }
  const prompt = `Given these dataset columns: ${profile.columns.map((c) => `${c.name} (${c.inferredType})`).join(', ')} and target "${profile.selectedTarget}" (${profile.task}), return JSON {"title":"concise human dataset title","note":"one-sentence modeling caution"}.`;
  const resp = await fetch(
    `https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key=${encodeURIComponent(key)}`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        contents: [{ parts: [{ text: prompt }] }],
        generationConfig: { responseMimeType: 'application/json' },
      }),
    },
  );
  if (!resp.ok) {
    throw new Error(`Gemini request failed (${resp.status}). Falling back to offline profiling.`);
  }
  const data = (await resp.json()) as any;
  const text = data?.candidates?.[0]?.content?.parts?.[0]?.text ?? '{}';
  try {
    return JSON.parse(text) as { title?: string; note?: string };
  } catch {
    return {};
  }
}
