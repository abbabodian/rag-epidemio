# Image applicative : API FastAPI et interface Streamlit partagent la même
# image (voir docker-compose.yml pour les deux commandes de démarrage).
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        tesseract-ocr tesseract-ocr-fra \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
# torch en version CPU d'abord (le serveur n'a pas de GPU) : évite le
# téléchargement des ~5 Go de bibliothèques CUDA qui saturent le disque.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000 8501

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]