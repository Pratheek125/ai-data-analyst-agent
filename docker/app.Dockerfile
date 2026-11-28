# syntax=docker/dockerfile:1
# Image for the API and the Streamlit UI (same code, different start command;
# see docker-compose.yml).
#
#   docker build -f docker/app.Dockerfile -t ai-analyst-app:latest .
#
# Behind a TLS-intercepting proxy (corporate/university networks), pass its CA:
#   docker build --secret id=pip_ca,src=/path/to/ca.pem -f docker/app.Dockerfile ...
FROM python:3.13-slim

# Docker *CLI* only (no daemon): the API starts sandbox containers through the
# host's Docker, via the socket mounted in docker-compose.yml.
COPY --from=docker:29-cli /usr/local/bin/docker /usr/local/bin/docker

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements.txt .
RUN --mount=type=secret,id=pip_ca,required=false \
    if [ -f /run/secrets/pip_ca ]; then export PIP_CERT=/run/secrets/pip_ca; fi; \
    pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY ui ./ui
COPY .streamlit ./.streamlit
COPY data/samples ./data/samples

EXPOSE 8000 8501
CMD ["uvicorn", "app.api.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
