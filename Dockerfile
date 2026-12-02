FROM python:3.12-slim

# Prevent writing .pyc files on the read-only root filesystem and flush logs immediately
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VAULT_DB_PATH=/app/data/vault.db \
    INBOX_DIR=/app/inbox

WORKDIR /app

# Create non-root user with explicit UID/GID matching tmpfs ownership in docker-compose.yml
RUN groupadd --system --gid 1000 sandboxuser \
    && useradd --system --uid 1000 --gid sandboxuser --create-home sandboxuser

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/

# Prepare mount-point directories owned by sandboxuser
RUN mkdir -p /app/data /app/inbox /app/results \
    && chown -R sandboxuser:sandboxuser /app

USER sandboxuser

CMD ["python", "src/adversary_files.py"]
