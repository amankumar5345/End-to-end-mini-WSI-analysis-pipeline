FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    WSIPIPE_DEVICE=cpu

# OpenSlide system library (the guide's requirement for Linux images) and the
# minimal shared libs needed by headless OpenCV.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libopenslide0 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./
# CPU-only torch wheels: the default Linux wheels bundle CUDA (several GB).
RUN pip install --no-cache-dir -r requirements.txt \
        --index-url https://download.pytorch.org/whl/cpu \
        --extra-index-url https://pypi.org/simple

COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
COPY assets ./assets
COPY scripts ./scripts
RUN pip install --no-cache-dir -e . --no-deps

# Weights and data are mounted at runtime; nothing patient-related is baked in.
ENTRYPOINT ["python", "-m", "wsipipe"]
CMD ["--help"]
