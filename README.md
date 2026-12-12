# PredictStudio — Universal In-Browser ML Workbench

[![CI](https://github.com/uchitkamdar88/predict-studio/actions/workflows/ci.yml/badge.svg)](https://github.com/uchitkamdar88/predict-studio/actions/workflows/ci.yml)
[![Static SPA](https://img.shields.io/badge/Deploy-Vercel%20%7C%20Netlify-0066B1)](DEPLOY.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-16A34A.svg)](LICENSE)

A free, 100% client-side, static web app where anyone can drop any tabular dataset (cars, houses, sales, healthcare, finance) and automatically profile it, clean it without train/test leakage, train ML models inside a Web Worker, and predict live or in batch — **your data never leaves your browser**.

> **Live Demo:** `[Add your Vercel or Netlify URL after deploying — e.g. https://predict-studio.vercel.app]`

---

## Screenshots

| Step 1 — Upload & Built-In Samples | Step 2 — Offline Schema Profiling |
| :---: | :---: |
| ![Upload Step](docs/screenshots/upload_light.png) | ![Understand Step](docs/screenshots/understand_light.png) |

| Step 4 — Web Worker Leaderboard & Charts | Step 5 — Predict (Light Mode) |
| :---: | :---: |
| ![Train Step](docs/screenshots/train_light.png) | ![Predict Light](docs/screenshots/predict_light.png) |

| Step 5 — Predict (Dark Mode) | Mobile Responsive (`390 px`) |
| :---: | :---: |
| ![Predict Dark](docs/screenshots/predict_dark.png) | ![Mobile View](docs/screenshots/mobile_390.png) |

---

## Features

- **5-Step Guided Workflow** with IndexedDB persistence, undo/back navigation, and one-click Reset.
- **Universal File Parser**: Drag-and-drop or browse `.csv`, `.tsv`, `.xlsx` (with multi-sheet picker), and `.json` up to 20 MB; auto-detects delimiters (`,`, `;`, `\t`, `|`), BOM, UTF-8/Latin-1/UTF-16 encodings, quoted newlines, and normalizes duplicate/blank/unicode headers; downsamples datasets larger than 50,000 rows × 60 columns with a visible notice.
- **Offline Schema & Domain Intelligence**: Detects `numeric`, `currency` (`₹1,200`), `percent` (`14.5%`), `boolean`/`yes-no`, `date`, `categorical`, `text`, `id`, `constant`, and `all_null` columns; infers domain and human-readable title; ranks target candidates and flags leakage (`|r| >= 0.985`) and class imbalance. *(Optional BYO-key Gemini naming enhancement, OFF by default and stored in `sessionStorage` only.)*
- **Leakage-Free Preparation**: Deduplicates, drops missing-target rows, fits median/mode imputers, missingness flags (`>5%` null), optional IQR outlier capping, one-hot (`<=12` classes) / smoothed frequency+target encoding (`>12` classes), date decomposition (`year`, `month`, `dow`), and scaling strictly on the training split (time-ordered split when a date/year column exists, else seeded 80/20 + 5-fold CV).
- **Web Worker ML Engine**: Trains Ridge/Linear Regression, Random Forest, Gradient Boosting, k-NN, and Logistic Regression in a background Web Worker with live progress, Cancel button, naive baselines, feature importances, diagnostic charts, and honest weak-model warnings.
- **Interactive Prediction Studio**: Auto-generated form with min/max hints and defaults, 80% uncertainty range (residual quantiles), local feature drivers, live **What-If** slider, cross-model comparison, bulk CSV scoring with row-level validation, JSON model export/import, and plain Markdown report download.
- **Offline PWA & Responsive UI**: Light/Dark theme with system default, WCAG AA contrast, zero external fonts/trackers, and tested across `360px`, `390px`, `768px`, and `1440px`.

---

## How It Works

```mermaid
flowchart LR
    A[Upload CSV/TSV/XLSX/JSON<br/>or Built-in Sample] --> B[Offline Profiler<br/>Types, Domain, Target, Leakage]
    B --> C[Train/Test Split First<br/>Time-ordered or Seeded 80/20]
    C --> D[Fit Imputer, IQR, Encoders<br/>on Train Only]
    D --> E[Web Worker ML<br/>5-Fold CV + Test Leaderboard]
    E --> F[Predict Studio<br/>Intervals, What-If, Bulk CSV, JSON Export]
```

---

## Supported Formats & Limits

- **Formats**: `.csv`, `.tsv`, `.txt`, `.xlsx` / `.xls` (multi-sheet supported), `.json` (array of objects, `{ data: [...] }`, or columnar).
- **Privacy**: 100% static client-side execution. Zero backend uploads, zero tracking cookies, zero external font/script requests. (Only makes a network call if you explicitly opt in and paste your own Gemini API key.)
- **Browser Limits**: 20 MB max upload size; datasets exceeding **50,000 rows** or **60 columns** are automatically downsampled/truncated with a visible notice.

---

## About the Demo Data

- **BMW Sales Demo (`public/samples/bmw_sales_data.csv`, 10,050 rows)**: This BMW sales dataset is **synthetic**, generated with ChatGPT, is **NOT real BMW sales data**, and was created strictly for learning and portfolio use. Results generated on it are **not** business, pricing, or financial advice. *Not affiliated with or endorsed by BMW; BMW is a trademark of its owner.*
- **House Prices (`public/samples/house_prices.csv`, 1,000 rows)** and **Restaurant Sales (`public/samples/restaurant_sales.csv`, 1,000 rows)**: Synthetic tabular benchmarks generated deterministically by `scripts/generate-data.mjs`.

---

## Limitations

- Predictions are statistical estimates fitted on the uploaded sample, not causal guarantees.
- **Tree models cannot extrapolate beyond the range of the training data.** When you enter a numeric value outside observed training bounds (for example, a future year beyond the dataset range), the app displays an explicit extrapolation warning.
- In-browser JavaScript training is designed for small-to-medium tabular datasets (up to 50,000 rows × 60 columns).

---

## Tech Stack

- **Frontend**: React 18, TypeScript, Vite, Tailwind CSS v4, Recharts (lazy-loaded)
- **Parsing**: PapaParse (CSV/TSV), SheetJS `xlsx` (lazy-loaded for Excel)
- **In-Browser ML**: `ml-matrix` (Ridge/Linear), `ml-random-forest`, custom TypeScript Gradient Boosted Trees, k-NN, Logistic Regression inside a Web Worker
- **Testing & Quality**: Vitest, Playwright, ESLint, Lighthouse

---

## Commands

```bash
# Install dependencies
npm install

# Regenerate built-in samples and edge-case test fixtures
npm run generate:data

# Start dev server
npm run dev

# Typecheck, lint, unit tests, production build, and Playwright E2E
npm run typecheck
npm run lint
npm run test
npm run build
npm run test:e2e
```

See **[DEPLOY.md](DEPLOY.md)** for step-by-step free deployment to **Vercel** or **Netlify**.

---

## Project Structure

```text
.
├── docs/
│   ├── ci-workflow.yml             # GitHub Actions CI template (copy to .github/workflows/ci.yml)
│   └── screenshots/                # Desktop & mobile Light/Dark screenshots
├── legacy/                         # Original Streamlit/Python app (preserved untouched)
├── public/
│   ├── samples/                    # Built-in BMW, House Prices, Restaurant CSVs
│   ├── favicon.svg
│   ├── manifest.webmanifest
│   └── sw.js                       # Offline PWA cache
├── scripts/generate-data.mjs       # Generates sample datasets & edge-case fixtures
├── src/
│   ├── components/                 # 5-step UI + lazy-loaded ChartsPanel
│   ├── data/                       # parser.ts, profiler.ts, preprocessor.ts
│   ├── ml/                         # metrics.ts, models.ts, trainer.ts, worker.ts, predict.ts
│   ├── styles/tokens.css           # Light/Dark design tokens & fluid typography
│   └── utils/                      # seeded PRNG & IndexedDB storage
├── tests/
│   ├── fixtures/                   # 18 edge-case CSV/TSV/XLSX fixtures
│   ├── unit/                       # Vitest unit tests
│   └── e2e/                        # Playwright E2E & responsive viewport specs
├── netlify.toml                    # Netlify static build + SPA + CSP headers
├── vercel.json                     # Vercel SPA rewrite + cache + CSP headers
├── DEPLOY.md                       # Beginner deployment guide
└── LICENSE                         # MIT License
```

---

## Roadmap

- Optional client-side ONNX export for trained linear/tree models
- Automated k-fold hyperparameter search toggle for smaller datasets
- Multi-column what-if sensitivity grid

## License

Released under the [MIT License](LICENSE).
