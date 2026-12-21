# API and worker image (the same image, two commands; see docker-compose.yml)
FROM docker:28-cli AS docker-cli

FROM python:3.12-slim
# lightgbm needs OpenMP; the worker needs the docker client to start sandbox containers
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=docker-cli /usr/local/bin/docker /usr/local/bin/docker

WORKDIR /srv
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml ./
COPY shagent ./shagent
RUN pip install --no-cache-dir ".[service]"

RUN useradd --uid 10001 --create-home app \
    && mkdir -p /storage /models && chown app:app /storage /models
USER app
ENV SHAGENT_STORAGE=/storage HF_HOME=/models PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["uvicorn", "--factory", "shagent.service.api:create_app", "--host", "0.0.0.0", "--port", "8000"]
