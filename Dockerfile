# Dockerfile for FHT Dean-Kawasaki Reproducibility
# SISC Reproducibility Badge Submission
#
# Build: docker build -t fht-deans .
# Run:   docker run -p 8888:8888 fht-deans
# Or run reproduce.sh: docker run fht-deans ./reproduce.sh

FROM python:3.9-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy pyproject.toml and src first for better layer caching
COPY pyproject.toml .
COPY src/ src/

# Install the package with all dependencies (dev + notebook + tqdm)
RUN pip install --no-cache-dir -e ".[all]"

# Copy remaining files (scripts, notebooks, tests, etc.)
COPY . .

# Make reproduce.sh executable
RUN chmod +x reproduce.sh

# Expose Jupyter port
EXPOSE 8888

# Default command: start Jupyter
CMD ["jupyter", "notebook", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root"]
