FROM python:3.10-slim

# Métadonnées
LABEL maintainer="your@email.com"
LABEL description="FINPREDICT - Bourse de Casablanca ML API"

# Set working directory
WORKDIR /app

# Copier requirements et installer dépendances
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copier le code source
COPY src/ ./src/
COPY config.yaml .
COPY models/ ./models/

# Exposer le port
EXPOSE 8000

# Healthcheck
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
  CMD python -c "import requests; requests.get('http://localhost:8000/health')"

# Commande de démarrage
CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
