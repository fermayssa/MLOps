FROM python:3.14.4

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLCONFIGDIR=/tmp/matplotlib

# libgomp1 : bibliotheque requise par LightGBM
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Utilisateur non-root (bonne pratique de securite)
RUN useradd --create-home --uid 1000 appuser
WORKDIR /app

# 1) Dependances d'abord : cette couche est mise en cache tant que le fichier ne change pas
COPY requirements-docker.txt .
RUN pip install -r requirements-docker.txt

# 2) Code de l'API et modele entraine
COPY --chown=appuser:appuser app.py model_pipeline.py ./
COPY --chown=appuser:appuser models/ ./models/

USER appuser
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
