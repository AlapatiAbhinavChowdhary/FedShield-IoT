FROM node:22-bookworm-slim AS frontend
WORKDIR /build
COPY package.json package-lock.json ./
RUN npm ci
COPY index.html vite.config.js ./
COPY src ./src
COPY public ./public
RUN npm run build

FROM python:3.12-slim-bookworm
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt ./
RUN pip install 'torch>=2.6,<3' --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements.txt
COPY backend ./backend
COPY scripts/cloud_start.py ./scripts/cloud_start.py
COPY --from=frontend /build/dist ./dist
RUN mkdir -p /app/artifacts
EXPOSE 10000
CMD ["python", "scripts/cloud_start.py"]
