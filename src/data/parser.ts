import Papa from 'papaparse';
import type { RawDataset } from '../types';
import { createRng } from '../utils/rng';

export const MAX_FILE_BYTES = 20 * 1024 * 1024; // 20 MB
export const MAX_ROWS = 50_000;
export const MAX_COLS = 60;

export type ParseResult =
  | { kind: 'ok'; dataset: RawDataset }
  | { kind: 'pick_sheet'; fileName: string; fileSizeBytes: number; sheetNames: string[]; buffer: ArrayBuffer };

function decodeTextBuffer(buffer: ArrayBuffer): { text: string; encoding: string; hadBom: boolean } {
  const bytes = new Uint8Array(buffer);
  let hadBom = false;

  if (bytes.length >= 3 && bytes[0] === 0xef && bytes[1] === 0xbb && bytes[2] === 0xbf) {
    hadBom = true;
    const text = new TextDecoder('utf-8').decode(bytes.subarray(3));
    return { text, encoding: 'UTF-8 (BOM stripped)', hadBom };
  }
  if (bytes.length >= 2 && bytes[0] === 0xff && bytes[1] === 0xfe) {
    hadBom = true;
    return { text: new TextDecoder('utf-16le').decode(bytes.subarray(2)), encoding: 'UTF-16LE', hadBom };
  }
  if (bytes.length >= 2 && bytes[0] === 0xfe && bytes[1] === 0xff) {
    hadBom = true;
    return { text: new TextDecoder('utf-16be').decode(bytes.subarray(2)), encoding: 'UTF-16BE', hadBom };
  }

  try {
    const text = new TextDecoder('utf-8', { fatal: true }).decode(bytes);
    return { text, encoding: 'UTF-8', hadBom };
  } catch {
    const text = new TextDecoder('windows-1252').decode(bytes);
    return { text, encoding: 'Latin-1 / Windows-1252 (auto-fallback)', hadBom };
  }
}

export function normalizeHeaders(rawHeaders: unknown[]): { headers: string[]; renamedCount: number } {
  const seen = new Map<string, number>();
  let renamedCount = 0;
  const headers: string[] = [];

  for (let i = 0; i < rawHeaders.length; i++) {
    let base = String(rawHeaders[i] ?? '').replace(/^\uFEFF/, '').trim();
    if (!base) {
      base = `column_${i + 1}`;
      renamedCount++;
    }
    const count = seen.get(base) ?? 0;
    seen.set(base, count + 1);
    if (count > 0) {
      headers.push(`${base}_${count + 1}`);
      renamedCount++;
    } else {
      headers.push(base);
    }
  }
  return { headers, renamedCount };
}

function finalizeDataset(
  name: string,
  sourceLabel: string,
  fileSizeBytes: number,
  rawColumns: string[],
  rawRows: Record<string, unknown>[],
  extraWarnings: string[] = [],
  meta: { delimiter?: string; encoding?: string; isBmwDemo?: boolean } = {},
): RawDataset {
  const warnings = [...extraWarnings];
  if (rawColumns.length === 0) {
    throw new Error('No columns found. Make sure the file has a valid header row.');
  }
  if (rawRows.length === 0) {
    throw new Error('The file contains headers only and 0 data rows.');
  }

  const originalRowCount = rawRows.length;
  const originalColCount = rawColumns.length;

  let columns = rawColumns;
  if (columns.length > MAX_COLS) {
    columns = columns.slice(0, MAX_COLS);
    warnings.push(`Dataset had ${originalColCount} columns; truncated to the first ${MAX_COLS} columns.`);
  }

  let rows = rawRows;
  let sampledDown = false;
  if (rows.length > MAX_ROWS) {
    sampledDown = true;
    const rng = createRng(42);
    const step = rows.length / MAX_ROWS;
    const sampled: Record<string, unknown>[] = [];
    for (let i = 0; i < MAX_ROWS; i++) {
      const idx = Math.min(rows.length - 1, Math.floor((i + rng() * 0.5) * step));
      sampled.push(rows[idx]);
    }
    rows = sampled;
    warnings.push(
      `Dataset had ${originalRowCount.toLocaleString()} rows; sampled down to ${MAX_ROWS.toLocaleString()} rows for fast in-browser training.`,
    );
  }

  // Project rows to active columns & trim string cell whitespace
  const normalizedRows = rows.map((row) => {
    const cleanRow: Record<string, unknown> = {};
    for (const col of columns) {
      const val = row[col];
      cleanRow[col] = typeof val === 'string' ? val.trim() : val;
    }
    return cleanRow;
  });

  if (normalizedRows.length === 1) {
    warnings.push('Dataset contains only 1 row — train/test evaluation cannot run until more rows are added.');
  } else if (normalizedRows.length < 30) {
    warnings.push(`Small dataset (${normalizedRows.length} rows). Metrics may be noisy; >= 30 rows recommended.`);
  }

  return {
    name,
    sourceLabel,
    fileSizeBytes,
    columns,
    rows: normalizedRows,
    originalRowCount,
    originalColCount,
    sampledDown,
    delimiter: meta.delimiter,
    encoding: meta.encoding,
    warnings,
    isBmwDemo: meta.isBmwDemo,
  };
}

function detectDelimiter(sampleText: string): string {
  const firstLines = sampleText.split(/\r?\n/).slice(0, 5).join('\n');
  const candidates = [',', ';', '\t', '|'];
  let best = ',';
  let bestCount = 0;
  for (const delim of candidates) {
    const count = firstLines.split(delim).length - 1;
    if (count > bestCount) {
      bestCount = count;
      best = delim;
    }
  }
  return best;
}

export function parseCsvText(
  text: string,
  fileName: string,
  fileSizeBytes: number,
  extraWarnings: string[] = [],
  encoding = 'UTF-8',
  isBmwDemo = false,
): RawDataset {
  const cleanedText = text.replace(/^\uFEFF/, '');
  if (!cleanedText.trim()) {
    throw new Error('The uploaded file is empty (0 bytes of data).');
  }

  const delimiter = detectDelimiter(cleanedText);
  const parsed = Papa.parse<string[]>(cleanedText, {
    delimiter,
    header: false,
    skipEmptyLines: 'greedy',
  });

  if (!parsed.data || parsed.data.length === 0) {
    throw new Error('Could not parse any rows from this file.');
  }

  const [rawHeaderRow, ...dataRows] = parsed.data;
  if (!rawHeaderRow || rawHeaderRow.length === 0) {
    throw new Error('Missing header row.');
  }
  if (dataRows.length === 0) {
    throw new Error('The file contains a header row only and 0 data rows.');
  }

  const { headers, renamedCount } = normalizeHeaders(rawHeaderRow);
  const warnings = [...extraWarnings];
  if (renamedCount > 0) {
    warnings.push(`Normalized ${renamedCount} blank or duplicate column header(s).`);
  }

  const rowObjects = dataRows.map((arr) => {
    const obj: Record<string, unknown> = {};
    for (let i = 0; i < headers.length; i++) {
      obj[headers[i]] = arr[i] ?? '';
    }
    return obj;
  });

  return finalizeDataset(
    fileName.replace(/\.[^.]+$/, ''),
    fileName,
    fileSizeBytes,
    headers,
    rowObjects,
    warnings,
    { delimiter: delimiter === '\t' ? 'TAB' : delimiter, encoding, isBmwDemo },
  );
}

export function parseJsonText(text: string, fileName: string, fileSizeBytes: number): RawDataset {
  const trimmed = text.replace(/^\uFEFF/, '').trim();
  if (!trimmed) {
    throw new Error('The uploaded JSON file is empty.');
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(trimmed);
  } catch (err) {
    throw new Error(`Invalid JSON syntax: ${err instanceof Error ? err.message : String(err)}`);
  }

  let rowsArray: Record<string, unknown>[] = [];
  if (Array.isArray(parsed)) {
    rowsArray = parsed.filter((item): item is Record<string, unknown> => !!item && typeof item === 'object' && !Array.isArray(item));
  } else if (parsed && typeof parsed === 'object') {
    const obj = parsed as Record<string, unknown>;
    const candidate = obj.data ?? obj.rows ?? obj.records;
    if (Array.isArray(candidate)) {
      rowsArray = candidate.filter((item): item is Record<string, unknown> => !!item && typeof item === 'object');
    } else {
      // Support columnar JSON { colA: [...], colB: [...] }
      const keys = Object.keys(obj);
      if (keys.length > 0 && keys.every((k) => Array.isArray(obj[k]))) {
        const len = (obj[keys[0]] as unknown[]).length;
        for (let i = 0; i < len; i++) {
          const row: Record<string, unknown> = {};
          for (const k of keys) row[k] = (obj[k] as unknown[])[i];
          rowsArray.push(row);
        }
      }
    }
  }

  if (rowsArray.length === 0) {
    throw new Error('JSON must be a non-empty array of objects (or { data: [...] }).');
  }

  const rawKeys = Array.from(new Set(rowsArray.flatMap((r) => Object.keys(r))));
  const { headers } = normalizeHeaders(rawKeys);
  const remappedRows = rowsArray.map((r) => {
    const out: Record<string, unknown> = {};
    rawKeys.forEach((origKey, idx) => {
      out[headers[idx]] = r[origKey] ?? '';
    });
    return out;
  });

  return finalizeDataset(
    fileName.replace(/\.[^.]+$/, ''),
    fileName,
    fileSizeBytes,
    headers,
    remappedRows,
    [],
    { encoding: 'UTF-8 JSON' },
  );
}

export async function parseXlsxBuffer(
  buffer: ArrayBuffer,
  fileName: string,
  fileSizeBytes: number,
  chosenSheet?: string,
): Promise<ParseResult> {
  let XLSX: typeof import('xlsx');
  try {
    const mod = await import('xlsx');
    XLSX = ((mod as any).default ?? mod) as typeof import('xlsx');
  } catch (err) {
    throw new Error(`Failed to load Excel parser: ${err instanceof Error ? err.message : String(err)}`);
  }

  let workbook: import('xlsx').WorkBook;
  try {
    workbook = XLSX.read(new Uint8Array(buffer), { type: 'array' });
  } catch {
    throw new Error('This Excel file appears to be corrupted or is not a valid .xlsx/.xls workbook.');
  }

  if (!workbook.SheetNames || workbook.SheetNames.length === 0) {
    throw new Error('The Excel workbook contains no worksheets.');
  }

  if (workbook.SheetNames.length > 1 && !chosenSheet) {
    return {
      kind: 'pick_sheet',
      fileName,
      fileSizeBytes,
      sheetNames: workbook.SheetNames,
      buffer,
    };
  }

  const targetSheetName = chosenSheet && workbook.SheetNames.includes(chosenSheet) ? chosenSheet : workbook.SheetNames[0];
  const sheet = workbook.Sheets[targetSheetName];
  const matrix = XLSX.utils.sheet_to_json<unknown[]>(sheet, { header: 1, defval: '' });

  if (!matrix || matrix.length === 0) {
    throw new Error(`Worksheet "${targetSheetName}" is empty.`);
  }

  const [rawHeaderRow, ...dataRows] = matrix;
  if (dataRows.length === 0) {
    throw new Error(`Worksheet "${targetSheetName}" contains headers only and 0 data rows.`);
  }

  const { headers, renamedCount } = normalizeHeaders(rawHeaderRow);
  const warnings: string[] = [];
  if (renamedCount > 0) {
    warnings.push(`Normalized ${renamedCount} blank or duplicate column header(s).`);
  }

  const rowObjects = dataRows
    .filter((row) => Array.isArray(row) && row.some((cell) => cell !== '' && cell !== null && cell !== undefined))
    .map((arr) => {
      const obj: Record<string, unknown> = {};
      for (let i = 0; i < headers.length; i++) {
        obj[headers[i]] = arr[i] ?? '';
      }
      return obj;
    });

  return {
    kind: 'ok',
    dataset: finalizeDataset(
      fileName.replace(/\.[^.]+$/, ''),
      `${fileName} (${targetSheetName})`,
      fileSizeBytes,
      headers,
      rowObjects,
      warnings,
      { encoding: 'XLSX' },
    ),
  };
}

export async function parseUploadedFile(
  file: { name: string; size: number; arrayBuffer: () => Promise<ArrayBuffer> },
  chosenSheet?: string,
): Promise<ParseResult> {
  if (file.size === 0) {
    throw new Error('The uploaded file is empty (0 bytes).');
  }
  if (file.size > MAX_FILE_BYTES) {
    const mb = (file.size / (1024 * 1024)).toFixed(1);
    throw new Error(`File size (${mb} MB) exceeds the 20 MB browser limit. Please upload a smaller slice.`);
  }

  const ext = file.name.split('.').pop()?.toLowerCase() ?? '';
  const allowedExts = new Set(['csv', 'tsv', 'txt', 'json', 'xlsx', 'xls']);
  if (!allowedExts.has(ext)) {
    throw new Error(
      `Unsupported file extension ".${ext}". Please upload a .csv, .tsv, .xlsx, or .json dataset.`,
    );
  }

  const buffer = await file.arrayBuffer();
  const bytes = new Uint8Array(buffer);

  // Guard against binary files (e.g. PNG/PDF/ZIP) renamed as .csv
  const looksZip = bytes.length >= 2 && bytes[0] === 0x50 && bytes[1] === 0x4b;
  if (ext === 'xlsx' || ext === 'xls') {
    if (!looksZip && ext === 'xlsx') {
      throw new Error('The .xlsx file is corrupted (missing ZIP/OOXML signature).');
    }
    return parseXlsxBuffer(buffer, file.name, file.size, chosenSheet);
  }

  if (looksZip) {
    throw new Error('This file looks like a binary ZIP/XLSX archive, not plain text. Rename it to .xlsx to import.');
  }

  // Check for obvious null bytes in non-UTF16 files (e.g. PDF/image masquerading as CSV)
  const isUtf16 = bytes.length >= 2 && ((bytes[0] === 0xff && bytes[1] === 0xfe) || (bytes[0] === 0xfe && bytes[1] === 0xff));
  if (!isUtf16 && bytes.slice(0, 512).includes(0)) {
    throw new Error('File contains binary null bytes and does not appear to be a valid text table.');
  }

  const { text, encoding } = decodeTextBuffer(buffer);
  const warnings: string[] = [];
  if (encoding.includes('Latin-1')) {
    warnings.push('Non-UTF-8 characters detected; decoded automatically using Latin-1 / Windows-1252.');
  }

  if (ext === 'json') {
    return { kind: 'ok', dataset: parseJsonText(text, file.name, file.size) };
  }

  return {
    kind: 'ok',
    dataset: parseCsvText(text, file.name, file.size, warnings, encoding),
  };
}
