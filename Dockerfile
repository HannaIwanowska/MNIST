# syntax=docker/dockerfile:1

FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.10.12 /uv /uvx /bin/

# Compile bytecode at build time, copy from the cache mount instead of hardlinking,
# and use the Python interpreter from the base image.
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install dependencies in a separate layer, cached until pyproject.toml or uv.lock changes.
# On Linux, torch and torchvision resolve to CPU-only builds (see [tool.uv.sources]).
COPY pyproject.toml uv.lock .python-version ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project

# README.md is required to build the package (readme field in pyproject.toml).
COPY README.md ./
COPY src ./src
COPY models ./models
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev

ENV PATH="/app/.venv/bin:$PATH" \
    MODEL_PATH=/app/models/mnist_model

RUN useradd --create-home appuser
USER appuser

EXPOSE 8000

CMD ["uvicorn", "mnist.api:app", "--host", "0.0.0.0", "--port", "8000"]
