# Deployment Guide (100% Free Hosting)

This guide walks you through publishing the **BMW Sales Prediction System** to GitHub and deploying it live at **$0 cost** on **Streamlit Community Cloud** (recommended), with **Hugging Face Spaces** and **Docker** as free fallbacks.

---

## Prerequisites

- A free [GitHub](https://github.com) account
- Git installed locally (`git --version`)
- Local repository already committed on branch `main` (every file is `< 5 MB`, total repo `< 10 MB`, no Git LFS required)

---

## Option A — Streamlit Community Cloud (Primary, Free)

### Step 1: Create a Public GitHub Repository

1. Sign in to GitHub and click **New repository** (top-right `+` menu).
2. Repository name: `bmw-sales-prediction-system`
3. Set visibility to **Public** (required for free Streamlit Community Cloud).
4. **Do NOT** initialize with a README, `.gitignore`, or license (this project already includes them).
5. Click **Create repository**.

### Step 2: Push Your Local Repository to GitHub

Run these commands from your project folder (`bmw-sales-prediction-system`):

```bash
git remote add origin https://github.com/<your-username>/bmw-sales-prediction-system.git
git branch -M main
git push -u origin main
```

Replace `<your-username>` with your GitHub username.

### Step 3: Connect & Deploy on Streamlit Community Cloud

1. Go to [https://share.streamlit.io](https://share.streamlit.io) and sign in with your GitHub account.
2. Click **Create app** -> **Yep, I have an app**.
3. Fill in the deployment fields:
   - **Repository**: `<your-username>/bmw-sales-prediction-system`
   - **Branch**: `main`
   - **Main file path**: `app.py`
4. Click **Advanced settings...** and set:
   - **Python version**: `3.11`
   - **Secrets**: Leave blank (no API keys or secrets are required).
5. Click **Deploy!**

### Step 4: Verify the Live App

Wait ~1–2 minutes for the container build (`pip install -r requirements.txt`) to complete, then verify:
- All 8 sidebar pages load without errors.
- **Dashboard** filters update KPIs and charts.
- **Sales Prediction** displays predicted units ± 80% interval and local drivers.
- **Future Year Forecast** shows the extrapolation notice and Conservative / Base / Optimistic scenarios.
- Update the live-demo link in `README.md` with your `https://<your-app>.streamlit.app` URL.

---

## Option B — Hugging Face Spaces (Free Fallback)

### Streamlit SDK Space

1. Create a new Space at [https://huggingface.co/new-space](https://huggingface.co/new-space):
   - **Space SDK**: `Streamlit`
   - **Visibility**: `Public`
   - **Hardware**: `CPU basic · 2 vCPU · 16 GB (Free)`
2. Copy the YAML header from `deploy/huggingface_space_frontmatter.yml` to the very top of your Space's `README.md` (with `sdk: streamlit`, `python_version: "3.11"`, `app_file: app.py`).
3. Push the repository to your Hugging Face Space remote, or sync via GitHub Actions.

### Docker Space (Alternative)

1. Create a new Space choosing **Space SDK: Docker (Blank)**.
2. Set `app_port: 7860` in the Space `README.md` YAML frontmatter and add Space variable `PORT=7860` (or rely on the provided `Dockerfile`, which honors `$PORT`).

---

## Option C — Local / Self-Hosted Docker

Build and run the production container locally to mirror cloud hosting:

```bash
docker build -t bmw-sales-app .
docker run --rm -p 8501:8501 --memory="800m" bmw-sales-app
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## Local Verification Before Pushing

Run the automated test suite, linter, and smoke health check before pushing updates:

```bash
ruff check .
pytest -v
python scripts/smoke_check.py
```

### Environment Variables (`.env.example`)

No `.env` file is required in production. Defaults are loaded automatically relative to the repository root:

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `APP_ENV` | `production` | Set to `development` locally to reveal the sidebar Retrain button |
| `PORT` | `8501` | Server port (overridden automatically on cloud hosts) |
| `BMW_DATA_PATH` | `data/bmw_sales_data.csv` | Historical dataset path |
| `BMW_MODELS_DIR` | `models` | Trained model artifacts directory |
| `LOG_LEVEL` | `INFO` | Python logging verbosity |
