FROM python:3.11-slim

# Install system dependencies if any are needed for PDF generation or building packages
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Set up a new user named "user" with user ID 1000 (Required for Hugging Face Spaces)
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH

# Set working directory
WORKDIR $HOME/app

# Copy the application files
COPY --chown=user . $HOME/app

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download the embedding model so it's baked into the Docker image
# This prevents downloading it on every server restart!
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# Create chroma_data directory with permissions
RUN mkdir -p $HOME/app/chroma_data && chmod 777 $HOME/app/chroma_data

# Expose port 7860 (Default for Hugging Face Spaces)
EXPOSE 7860

# Run the FastAPI application using Uvicorn
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
