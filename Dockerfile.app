FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src

RUN apt-get update && apt-get install -y --no-install-recommends \
        libopenslide0 \
        libglib2.0-0 \
        curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-demo.txt ./
RUN pip install -r requirements-demo.txt

COPY .streamlit ./.streamlit
COPY app ./app
COPY src ./src
COPY configs ./configs
COPY assets ./assets
COPY results ./results
COPY docs ./docs

# ONNX weights are intentionally not baked into the image (53 MB, gitignored).
# Mount them read-only:  -v "$(pwd)/weights:/app/weights"

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD curl -fsS http://localhost:8501/_stcore/health || exit 1

CMD ["python", "-m", "streamlit", "run", "app/Home.py", \
     "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
