# Base image with Python runtime.
FROM python:3.11-slim

# Set working directory inside container.
WORKDIR /app

# Copy dependency list first to leverage Docker layer caching.
COPY requirements.txt .

# Install Python packages used by the app.
RUN pip install --no-cache-dir -r requirements.txt

# Copy the full project into the container image.
COPY . .

# Hugging Face Spaces serves this container on port 7860.
EXPOSE 7860

# Health check used by platform/container runtime.
HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860/health')" || exit 1

# Start FastAPI server when container launches.
CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "7860"]
