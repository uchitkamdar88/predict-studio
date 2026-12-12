import fs from 'node:fs';
import path from 'node:path';
import { expect, test, type Page } from '@playwright/test';

const FIXTURES = path.resolve(process.cwd(), 'tests', 'fixtures');

function attachConsoleGuard(page: Page): string[] {
  const errors: string[] = [];
  page.on('pageerror', (err) => errors.push(`pageerror: ${err.message}`));
  page.on('console', (msg) => {
    if (msg.type() === 'error') {
      errors.push(`console.error: ${msg.text()}`);
    }
  });
  return errors;
}

async function runSampleEndToEnd(page: Page, buttonLabel: string, expectedTarget: string) {
  await page.goto('/');
  await page.getByRole('button', { name: buttonLabel }).click();
  await expect(page.getByRole('button', { name: 'Continue to Understand Schema' })).toBeEnabled({ timeout: 10_000 });
  await page.getByRole('button', { name: 'Continue to Understand Schema' }).click();

  await expect(page.locator('#target-col-select')).toHaveValue(expectedTarget);
  await page.getByRole('button', { name: 'Continue to Prepare Split' }).click();

  await expect(page.getByRole('button', { name: 'Continue to Train Models' })).toBeEnabled();
  await page.getByRole('button', { name: 'Continue to Train Models' }).click();

  await page.getByRole('button', { name: 'Start Training' }).click();
  await expect(page.getByRole('button', { name: 'Continue to Predict & Export' })).toBeEnabled({ timeout: 35_000 });
  await page.getByRole('button', { name: 'Continue to Predict & Export' }).click();

  await expect(page.getByTestId('prediction-result-card')).toBeVisible();
  await expect(page.getByTestId('prediction-result-card')).toContainText(expectedTarget);
}

test.describe('Universal PredictStudio E2E', () => {
  test('full happy path on all 3 built-in samples', async ({ page }) => {
    const errors = attachConsoleGuard(page);

    await runSampleEndToEnd(page, 'Load BMW Sales Demo', 'Units_Sold');
    await page.getByRole('button', { name: 'Reset' }).click();
    await expect(page.getByRole('button', { name: 'Load House Prices' })).toBeVisible();
    await page.waitForTimeout(250);

    await runSampleEndToEnd(page, 'Load House Prices', 'price_inr');
    await page.getByRole('button', { name: 'Reset' }).click();
    await expect(page.getByRole('button', { name: 'Load Restaurant Sales' })).toBeVisible();
    await page.waitForTimeout(250);

    await runSampleEndToEnd(page, 'Load Restaurant Sales', 'daily_revenue_inr');

    expect(errors).toEqual([]);
  });

  test('handles every edge-case fixture gracefully without crashes', async ({ page }) => {
    const errors = attachConsoleGuard(page);
    await page.goto('/');

    const rejectedFixtures = ['empty.csv', 'header_only.csv', 'corrupted.xlsx'];
    for (const fname of rejectedFixtures) {
      await page.getByTestId('file-upload-input').setInputFiles(path.join(FIXTURES, fname));
      await expect(page.getByRole('alert')).toBeVisible({ timeout: 5000 });
    }

    // Multi-sheet XLSX shows sheet picker, then loads HR_Attrition
    await page.getByTestId('file-upload-input').setInputFiles(path.join(FIXTURES, 'multisheet.xlsx'));
    await expect(page.getByRole('button', { name: 'Load "HR_Attrition"' })).toBeVisible();
    await page.getByRole('button', { name: 'Load "HR_Attrition"' }).click();
    await expect(page.getByRole('button', { name: 'Continue to Understand Schema' })).toBeEnabled();

    const acceptedFixtures = [
      'one_row.csv',
      'tiny_15_rows.csv',
      'no_numeric.csv',
      'all_null_col.csv',
      'constant_target.csv',
      'messy_headers.csv',
      'semicolon.csv',
      'tab_delimited.tsv',
      'latin1.csv',
      'classification_binary.csv',
      'classification_imbalanced.csv',
      'missing_target.csv',
      'currency_percent_dates.csv',
    ];
    for (const fname of acceptedFixtures) {
      await page.getByTestId('file-upload-input').setInputFiles(path.join(FIXTURES, fname));
      await expect(page.getByText(`Loaded: ${fname}`)).toBeVisible({ timeout: 8000 });
    }

    expect(errors).toEqual([]);
  });

  test('supports theme toggle, refresh persistence, cancel training, bad bulk CSV, and model export/import', async ({ page }) => {
    const errors = attachConsoleGuard(page);
    await page.goto('/');

    // Theme toggle
    await page.getByRole('button', { name: /Switch to (dark|light) theme/i }).click();
    const themeAttr = await page.locator('html').getAttribute('data-theme');
    expect(['light', 'dark']).toContain(themeAttr);

    // Load House Prices -> go to Step 3 -> refresh -> stays on Step 3
    await page.getByRole('button', { name: 'Load House Prices' }).click();
    await page.getByRole('button', { name: 'Continue to Understand Schema' }).click();
    await page.getByRole('button', { name: 'Continue to Prepare Split' }).click();
    await expect(page.getByText('3. Automatic Data Preparation (Zero Leakage)')).toBeVisible();
    await page.waitForTimeout(300);
    await page.reload();
    await expect(page.getByText('3. Automatic Data Preparation (Zero Leakage)')).toBeVisible({ timeout: 8000 });

    // Step 4: test Cancel Training on BMW demo (10k rows) then complete on House Prices
    await page.getByRole('button', { name: 'Reset' }).click();
    await page.getByRole('button', { name: 'Load BMW Sales Demo' }).click();
    await page.getByRole('button', { name: 'Continue to Understand Schema' }).click();
    await page.getByRole('button', { name: 'Continue to Prepare Split' }).click();
    await page.getByRole('button', { name: 'Continue to Train Models' }).click();
    await page.getByRole('button', { name: 'Start Training' }).click();
    await page.getByRole('button', { name: 'Cancel Training' }).click();
    await expect(page.getByRole('button', { name: 'Start Training' })).toBeVisible();

    // Switch back to House Prices for fast completion & Step 5 tests
    await page.getByRole('button', { name: 'Reset' }).click();
    await expect(page.getByRole('button', { name: 'Load House Prices' })).toBeVisible();
    await page.waitForTimeout(250);
    await runSampleEndToEnd(page, 'Load House Prices', 'price_inr');

    // Capture initial prediction text
    const predBefore = await page.getByTestId('prediction-result-card').innerText();

    // Bad bulk CSV triggers validation report
    await page.getByTestId('bulk-upload-input').setInputFiles(path.join(FIXTURES, 'bad_bulk.csv'));
    await expect(page.getByText(/Validation Report/i)).toBeVisible();

    // Export model JSON -> Import model JSON -> identical prediction
    const downloadPromise = page.waitForEvent('download');
    await page.getByRole('button', { name: 'Export Model JSON' }).click();
    const download = await downloadPromise;
    const exportedPath = path.join(FIXTURES, '_tmp_exported_model.json');
    await download.saveAs(exportedPath);

    await page.getByTestId('import-model-input').setInputFiles(exportedPath);
    await expect(page.getByText(/Using imported JSON model/i)).toBeVisible();
    const predAfter = await page.getByTestId('prediction-result-card').innerText();
    expect(predAfter).toEqual(predBefore);
    fs.unlinkSync(exportedPath);

    expect(errors).toEqual([]);
  });

  for (const vp of [
    { name: '360x640', width: 360, height: 640 },
    { name: '390x844', width: 390, height: 844 },
    { name: '768x1024', width: 768, height: 1024 },
    { name: '1440x900', width: 1440, height: 900 },
  ]) {
    test(`responsive layout with zero horizontal overflow at ${vp.name}`, async ({ page }) => {
      const errors = attachConsoleGuard(page);
      await page.setViewportSize({ width: vp.width, height: vp.height });
      await page.goto('/');

      const assertNoOverflow = async () => {
        const overflow = await page.evaluate(() => ({
          scrollW: document.documentElement.scrollWidth,
          innerW: window.innerWidth,
        }));
        expect(overflow.scrollW).toBeLessThanOrEqual(overflow.innerW + 1);
      };

      await assertNoOverflow();
      await page.getByRole('button', { name: 'Load House Prices' }).click();
      const btn2 = page.getByRole('button', { name: 'Continue to Understand Schema' });
      await expect(btn2).toBeVisible();
      await btn2.click();

      await assertNoOverflow();
      const btn3 = page.getByRole('button', { name: 'Continue to Prepare Split' });
      await expect(btn3).toBeVisible();
      await btn3.click();

      await assertNoOverflow();
      const btn4 = page.getByRole('button', { name: 'Continue to Train Models' });
      await expect(btn4).toBeVisible();
      await btn4.click();

      await assertNoOverflow();
      const trainBtn = page.getByRole('button', { name: 'Start Training' });
      await expect(trainBtn).toBeVisible();
      await trainBtn.click();
      const btn5 = page.getByRole('button', { name: 'Continue to Predict & Export' });
      await expect(btn5).toBeEnabled({ timeout: 35_000 });
      await btn5.click();

      await assertNoOverflow();
      await expect(page.getByTestId('prediction-result-card')).toBeVisible();
      expect(errors).toEqual([]);
    });
  }
});
