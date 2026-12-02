FROM ghcr.io/astral-sh/uv:0.13.9 AS uv
FROM python:3.12-slim

COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --extra dashboard --no-install-project
COPY README.md ./
COPY src ./src
COPY examples ./examples
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --extra dashboard \
    && mkdir -p /data \
    && chown 10001:10001 /data
ENV PATH="/app/.venv/bin:$PATH" EVALH_RUNS_DIR=/data/runs
USER 10001:10001
EXPOSE 8501
CMD ["streamlit", "run", "src/evalh/report/dashboard.py", "--server.address=0.0.0.0"]
