FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
COPY configs ./configs
COPY data/fixtures ./data/fixtures
RUN uv sync --locked --no-dev
# The raw Ames file is not redistributed, so the image ships a demonstration
# bundle built from the constructed fixture; the web form labels it as invented
# data. To serve the real promoted bundle, mount it over artifacts/advisor
# (see compose.yaml).
RUN uv run dsm-project --config configs/ames_fixture.toml select --reports reports/fixture \
 && uv run dsm-project --config configs/ames_fixture.toml promote \
      --reports reports/fixture --output artifacts/advisor --bootstrap 5

EXPOSE 8000
CMD ["uv", "run", "dsm-project", "serve-advisor", "--artifact", "artifacts/advisor", "--host", "0.0.0.0", "--port", "8000"]
