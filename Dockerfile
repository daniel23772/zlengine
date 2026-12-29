FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    ZLENGINE_DATA_DIR=/app/data

COPY requirements.txt requirements-lightgbm.txt ./
# LightGBM has no ARM64 wheel. On phones (arm64) use the scikit-learn backend;
# on x86_64 install LightGBM as well.
RUN pip install -r requirements.txt \
    && if [ "$(uname -m)" = "x86_64" ]; then pip install -r requirements-lightgbm.txt; \
       else echo "arm64: skipping lightgbm, scikit-learn fallback will be used"; fi

COPY zlengine ./zlengine
COPY tools ./tools
COPY tests ./tests

RUN mkdir -p /app/data
VOLUME ["/app/data"]
EXPOSE 8000

CMD ["python", "-m", "zlengine", "serve", "--host", "0.0.0.0", "--port", "8000"]
