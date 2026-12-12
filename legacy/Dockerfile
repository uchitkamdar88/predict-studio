FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    APP_ENV=production \
    PORT=8501

WORKDIR /app

# Create non-root user for security on Hugging Face Spaces / Docker hosts
RUN useradd -m -u 1000 appuser

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY --chown=appuser:appuser app.py ./
COPY --chown=appuser:appuser .streamlit ./.streamlit
COPY --chown=appuser:appuser assets ./assets
COPY --chown=appuser:appuser data ./data
COPY --chown=appuser:appuser models ./models
COPY --chown=appuser:appuser src ./src
COPY --chown=appuser:appuser ui ./ui

USER appuser

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request, os; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8501\")}/_stcore/health')" || exit 1

CMD ["sh", "-c", "streamlit run app.py --server.port=${PORT:-8501} --server.address=0.0.0.0 --server.headless=true"]
