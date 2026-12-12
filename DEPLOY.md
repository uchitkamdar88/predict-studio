# Deployment Guide (Free Static Hosting — Vercel or Netlify)

**PredictStudio** is a 100% static client-side web application. It requires **no backend**, **no database**, and **no API keys**.

---

## Step 1: Push to GitHub

1. Create a new public (or private) repository on [GitHub](https://github.com/new) named `universal-predict-studio` (or `bmw-sales-prediction-system`). Do **not** add a README or `.gitignore`.
2. From the project root, commit and push:

```bash
git add -A
git commit -m "Build PredictStudio universal client-side ML web app"
git remote add origin https://github.com/<your-username>/<your-repo>.git
git branch -M main
git push -u origin main
```

*(If `origin` already exists, use `git remote set-url origin ...` instead.)*

---

## Step 2A: Deploy on Vercel (Free Tier)

1. Go to [https://vercel.com/new](https://vercel.com/new) and sign in with GitHub.
2. Click **Import** next to your repository.
3. Vercel automatically reads `vercel.json`:
   - **Framework Preset**: Vite
   - **Build Command**: `npm run build`
   - **Output Directory**: `dist`
4. Leave Environment Variables empty and click **Deploy**.

---

## Step 2B: Deploy on Netlify (Free Tier)

1. Go to [https://app.netlify.com](https://app.netlify.com) and click **Add new site** -> **Import an existing project**.
2. Connect GitHub and pick your repository.
3. Netlify automatically reads `netlify.toml`:
   - **Build command**: `npm run build`
   - **Publish directory**: `dist`
4. Click **Deploy site**.

---

## Step 3: Post-Deploy Verification Checklist

- [ ] Open the deployed URL and verify **Try the Demo (BMW Sales)** runs all 5 steps to Step 5 Prediction.
- [ ] Verify **House Prices** and **Restaurant Sales** samples run end-to-end.
- [ ] Toggle **Dark Mode** and **Light Mode** in the header.
- [ ] Open browser DevTools Console -> confirm **0 errors**.
- [ ] Test on a mobile phone (or Chrome DevTools 390px viewport) -> confirm no horizontal scroll.
- [ ] Refresh mid-session -> confirm IndexedDB restores your dataset/step.
