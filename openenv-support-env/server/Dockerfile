FROM python:3.10-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy configuration files
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY env/ ./env/
COPY server/ ./server/

# Set working directory to project root for module imports
ENV PYTHONPATH=/app

# Expose port (default for HF Spaces)
EXPOSE 7860

# Run FastAPI
CMD ["python", "server/app.py"]
