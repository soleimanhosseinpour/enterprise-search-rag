FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir -e ".[models,qdrant]" --extra-index-url https://download.pytorch.org/whl/cpu
ENV INDEX_DIR=/app/indexes/current RETRIEVAL_MODE=hybrid
EXPOSE 8000
CMD ["uvicorn", "esearch.api:app", "--host", "0.0.0.0", "--port", "8000"]
