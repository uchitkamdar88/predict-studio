import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { MAX_COLS, MAX_FILE_BYTES, MAX_ROWS, parseJsonText, parseUploadedFile } from '../../src/data/parser';

const FIXTURES = path.resolve(process.cwd(), 'tests', 'fixtures');

function makeFileLike(filePath: string, overrideName?: string) {
  const buf = fs.readFileSync(filePath);
  return {
    name: overrideName ?? path.basename(filePath),
    size: buf.byteLength,
    arrayBuffer: async () => buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength),
  };
}

describe('parser edge cases', () => {
  it('rejects empty 0-byte file cleanly', async () => {
    await expect(parseUploadedFile(makeFileLike(path.join(FIXTURES, 'empty.csv')))).rejects.toThrow(/empty/i);
  });

  it('rejects header-only file cleanly', async () => {
    await expect(parseUploadedFile(makeFileLike(path.join(FIXTURES, 'header_only.csv')))).rejects.toThrow(/0 data rows/i);
  });

  it('warns on 1-row and <30-row files', async () => {
    const r1 = await parseUploadedFile(makeFileLike(path.join(FIXTURES, 'one_row.csv')));
    expect(r1.kind).toBe('ok');
    if (r1.kind === 'ok') {
      expect(r1.dataset.rows.length).toBe(1);
      expect(r1.dataset.warnings.some((w) => w.includes('1 row'))).toBe(true);
    }

    const r15 = await parseUploadedFile(makeFileLike(path.join(FIXTURES, 'tiny_15_rows.csv')));
    expect(r15.kind).toBe('ok');
    if (r15.kind === 'ok') {
      expect(r15.dataset.rows.length).toBe(15);
      expect(r15.dataset.warnings.some((w) => w.includes('Small dataset'))).toBe(true);
    }
  });

  it('handles BOM, duplicate/blank/unicode headers, trailing spaces, quoted newlines', async () => {
    const res = await parseUploadedFile(makeFileLike(path.join(FIXTURES, 'messy_headers.csv')));
    expect(res.kind).toBe('ok');
    if (res.kind === 'ok') {
      expect(res.dataset.columns).toEqual(['name', 'name_2', 'column_3', 'café_score', 'notes', 'target']);
      expect(res.dataset.rows[0].name).toBe('Alpha');
      expect(String(res.dataset.rows[0].notes)).toContain('line1\nline2');
    }
  });

  it('auto-detects semicolon and tab delimiters', async () => {
    const semi = await parseUploadedFile(makeFileLike(path.join(FIXTURES, 'semicolon.csv')));
    expect(semi.kind).toBe('ok');
    if (semi.kind === 'ok') {
      expect(semi.dataset.delimiter).toBe(';');
      expect(semi.dataset.columns).toEqual(['city', 'spend', 'visitors', 'sales']);
    }

    const tsv = await parseUploadedFile(makeFileLike(path.join(FIXTURES, 'tab_delimited.tsv')));
    expect(tsv.kind).toBe('ok');
    if (tsv.kind === 'ok') {
      expect(tsv.dataset.delimiter).toBe('TAB');
      expect(tsv.dataset.rows.length).toBe(45);
    }
  });

  it('decodes non-UTF-8 Latin-1 CSV cleanly', async () => {
    const res = await parseUploadedFile(makeFileLike(path.join(FIXTURES, 'latin1.csv')));
    expect(res.kind).toBe('ok');
    if (res.kind === 'ok') {
      expect(res.dataset.encoding).toContain('Latin-1');
      expect(String(res.dataset.rows[0].item)).toContain('Café');
    }
  });

  it('rejects wrong file extension, >20MB file, and corrupted XLSX', async () => {
    await expect(
      parseUploadedFile({ name: 'report.pdf', size: 100, arrayBuffer: async () => new ArrayBuffer(100) }),
    ).rejects.toThrow(/Unsupported file extension/i);

    await expect(
      parseUploadedFile({
        name: 'huge.csv',
        size: MAX_FILE_BYTES + 1,
        arrayBuffer: async () => new ArrayBuffer(10),
      }),
    ).rejects.toThrow(/20 MB/i);

    await expect(parseUploadedFile(makeFileLike(path.join(FIXTURES, 'corrupted.xlsx')))).rejects.toThrow(/corrupted/i);
  });

  it('prompts sheet selection on multi-sheet XLSX and parses chosen sheet', async () => {
    const file = makeFileLike(path.join(FIXTURES, 'multisheet.xlsx'));
    const pick = await parseUploadedFile(file);
    expect(pick.kind).toBe('pick_sheet');
    if (pick.kind === 'pick_sheet') {
      expect(pick.sheetNames).toEqual(['Retail_Sales', 'HR_Attrition']);
      const chosen = await parseUploadedFile(file, 'HR_Attrition');
      expect(chosen.kind).toBe('ok');
      if (chosen.kind === 'ok') {
        expect(chosen.dataset.columns).toContain('attrition');
        expect(chosen.dataset.rows.length).toBe(35);
      }
    }
  });

  it('parses JSON datasets and downsamples >50,000 rows / >60 cols with warning', () => {
    const manyCols = Array.from({ length: 65 }, (_, i) => `c${i}`);
    const rowObj: Record<string, number> = {};
    for (const c of manyCols) rowObj[c] = 1;
    const bigArr = Array.from({ length: MAX_ROWS + 50 }, () => ({ ...rowObj }));
    const ds = parseJsonText(JSON.stringify(bigArr), 'large.json', 1000);
    expect(ds.columns.length).toBe(MAX_COLS);
    expect(ds.rows.length).toBe(MAX_ROWS);
    expect(ds.sampledDown).toBe(true);
    expect(ds.warnings.length).toBeGreaterThanOrEqual(2);
  });
});
