FROM python:3.12-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 APP_PYTHON=python \
    DATABASE=/app/.runtime/knowledge.sqlite3 HF_HOME=/app/.runtime/huggingface \
    HF_HUB_DISABLE_XET=1 STREAMLIT_SERVER_PORT=7860 OMP_NUM_THREADS=2
WORKDIR /app
RUN useradd --create-home --uid 1000 assistant \
    && mkdir -p /app/.runtime && chown assistant:assistant /app/.runtime
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu 'torch==2.8.0' \
    && python -m pip install --no-cache-dir -r requirements.txt \
    && python -m pip check
COPY --chown=assistant:assistant backend backend
COPY --chown=assistant:assistant frontend frontend
COPY --chown=assistant:assistant scripts scripts
COPY --chown=assistant:assistant .streamlit .streamlit
USER assistant
EXPOSE 7860
CMD ["bash", "scripts/start.sh"]
