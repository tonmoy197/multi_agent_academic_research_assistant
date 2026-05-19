# ─────────────────────────────────────────────────────────────
# ResearchPilot — Production Dockerfile
# Build:  docker build -t researchpilot .
# Run:    docker run -p 8000:8000 --env-file .env researchpilot
# ─────────────────────────────────────────────────────────────

# Stage 1: Dependency builder
FROM python:3.11-slim AS builder

WORKDIR /build

# System dependencies needed for PDF processing and ML libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libssl-dev \
    libffi-dev \
    libpoppler-cpp-dev \
    poppler-utils \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies into a virtual environment
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt


# Stage 2: Runtime image
FROM python:3.11-slim AS runtime

WORKDIR /app

# Copy system libs needed at runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpoppler-cpp0v5 \
    poppler-utils \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy virtual environment
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copy application code
COPY . .

# Create required data directories
RUN mkdir -p data/uploads data/outputs data/cache data/chroma

# Non-root user for security
RUN useradd --create-home --shell /bin/bash researchpilot && \
    chown -R researchpilot:researchpilot /app
USER researchpilot

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

EXPOSE 8000

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app

CMD ["python", "main.py", "--server"]
