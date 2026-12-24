# Rock Climb Beta - container image. Runs anywhere Docker does, and on AWS Lambda
# as-is: the Lambda Web Adapter extension turns Lambda invocations into plain HTTP
# requests to the server (it does nothing outside Lambda). See deploy/README.md.
#
#   docker build --platform linux/amd64 -t rock-climb-beta .
#   docker run -p 8000:8000 rock-climb-beta        # then open http://localhost:8000
#
# models/ must hold the ONNX files first (./scripts/setup_models.sh) - they are not in git.
FROM public.ecr.aws/awsguru/aws-lambda-adapter:0.9.1 AS lambda-adapter

FROM python:3.12-slim
COPY --from=lambda-adapter /lambda-adapter /opt/extensions/lambda-adapter

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    YOLO_CONFIG_DIR=/tmp/ultralytics \
    MPLCONFIGDIR=/tmp/matplotlib \
    AWS_LWA_PORT=8000 \
    AWS_LWA_READINESS_CHECK_PATH=/api/health

# ultralytics pulls in opencv-python, which needs these shared libs even headless.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU-only torch first, so pip doesn't fetch the multi-GB CUDA build.
RUN pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY climbbeta/ climbbeta/
COPY web/ web/
COPY examples/ examples/
COPY models/ models/
COPY scripts/precompute_examples.py scripts/
COPY server.py .

RUN useradd --create-home app && chown -R app /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health')"
CMD ["python", "server.py", "--host", "0.0.0.0", "--port", "8000"]
