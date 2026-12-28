FROM python:3.11.9-slim-bookworm AS gateway
WORKDIR /app
RUN pip install --no-cache-dir fastapi==0.115.12 uvicorn==0.34.2 httpx==0.28.1 prometheus-client==0.21.1
COPY baseline /app/baseline
COPY common /app/common
COPY demo /app/demo
CMD ["python", "-m", "uvicorn", "demo.gateway:app", "--host", "0.0.0.0", "--port", "8080"]

FROM python:3.11.9-slim-bookworm AS gpu
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends build-essential libnuma1 && rm -rf /var/lib/apt/lists/*
COPY requirements-gpu.lock.txt /app/
# hf-xet downloads can break off; see common/fetch.py
RUN pip install --no-cache-dir -r requirements-gpu.lock.txt && pip uninstall -y hf-xet
COPY . /app
