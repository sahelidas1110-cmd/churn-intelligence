
# Use Python 3.12 slim image
FROM python:3.12-slim

# Set the working directory
WORKDIR /app

# Install uv 0.13.9
COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /uvx /bin/

# Configure Python and uv
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV UV_LINK_MODE=copy
ENV PATH="/app/.venv/bin:$PATH"

# Copy dependency configuration and project metadata
COPY pyproject.toml uv.lock README.md ./

# Copy application source code
COPY src/ ./src/

# Install locked production dependencies
RUN uv sync --frozen --no-dev

# Copy trained model artifacts
COPY artifacts/ ./artifacts/

# Copy Streamlit frontend
COPY app.py ./app.py

# Expose backend and frontend ports
EXPOSE 8000 8501

# Default service: FastAPI backend
CMD ["sh", "-c", "if [ \"$SERVICE_TYPE\" = \"streamlit\" ]; then streamlit run app.py --server.address 0.0.0.0 --server.port ${PORT:-8501}; else uvicorn churn_intelligence.api.main:app --host 0.0.0.0 --port ${PORT:-8000}; fi"]
