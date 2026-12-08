FROM node:24-bookworm-slim AS frontend
WORKDIR /web
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN VITE_PUBLIC_DEMO=true npm run build

FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements.txt
COPY backend backend
COPY ml ml
COPY scripts scripts
COPY configs configs
COPY experiments experiments
RUN python -m scripts.prepare_assets
COPY --from=frontend /web/dist frontend/dist
RUN useradd -m -u 1000 wardrobe && chown -R wardrobe runtime
USER wardrobe
EXPOSE 7860
CMD ["python", "-m", "uvicorn", "backend.hosted:app", "--host", "0.0.0.0", "--port", "7860"]
