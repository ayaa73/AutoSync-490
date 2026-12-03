# AutoSync API + web page.
#   docker build -t autosync .
#   docker run -p 8000:8000 -v "$PWD/models:/models" autosync      # then open http://localhost:8000
# models/ (in this repository) holds best.pt (trained head) and confidence.json (calibrator); see README "Model files".
ARG BASE=python:3.11-slim
FROM ${BASE}

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg git wget ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# PyTorch: CPU build by default. For an NVIDIA GPU build with
#   --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu124  and run with --gpus all
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN pip install --index-url ${TORCH_INDEX} "torch>=2.2"
COPY docker/requirements-serve.txt /tmp/requirements-serve.txt
RUN pip install -r /tmp/requirements-serve.txt

# Pretrained SyncNet + its S3FD face detector (joonson/syncnet_python, MIT licence), pinned to the commit we used.
ARG SYNCNET_COMMIT=907c0b579c2e2d83f0eae1b2ac9e720cde4e5623
ARG SKIP_WEIGHTS=0
RUN git clone -q https://github.com/joonson/syncnet_python /opt/syncnet_python \
    && cd /opt/syncnet_python && git checkout -q ${SYNCNET_COMMIT} \
    && if [ "${SKIP_WEIGHTS}" = "0" ]; then sh download_model.sh \
         && test $(stat -c%s data/syncnet_v2.model) -gt 40000000 \
         && test $(stat -c%s detectors/s3fd/weights/sfd_face.pth) -gt 80000000; fi

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY scripts ./scripts
COPY configs ./configs
# the trained head and the confidence file are tiny (< 1 MB), so they are baked into the image
COPY models /models
ENV PYTHONPATH=/app/src \
    AUTOSYNC_SYNCNET=/opt/syncnet_python \
    AUTOSYNC_CKPT=/models/best.pt \
    AUTOSYNC_CONF=/models/confidence_m1_mixclean_seed0_w80.json \
    AUTOSYNC_WORK=/tmp/autosync_jobs
RUN useradd -m -u 1000 autosync && mkdir -p /tmp/autosync_jobs && chown -R autosync /tmp/autosync_jobs
USER autosync
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status==200 else 1)"
CMD ["uvicorn", "autosync.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
