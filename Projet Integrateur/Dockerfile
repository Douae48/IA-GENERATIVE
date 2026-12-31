FROM ghcr.io/astral-sh/uv:0.9.18 AS uv
FROM python:3.11-slim
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
RUN sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources && apt-get update && apt-get install -y --no-install-recommends tesseract-ocr libgomp1 && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml uv.lock README.md ./
ARG PROFILE=full
ENV UV_HTTP_TIMEOUT=240 UV_CONCURRENT_DOWNLOADS=6
RUN uv venv && uv pip install fastapi==0.170.8 httpx uvicorn==0.55.0 pymupdf pillow qdrant-client==1.21.0 scikit-learn streamlit==1.68.0 mcp==1.30.0 python-telegram-bot==22.8 langgraph==1.2.24
RUN if [ "$PROFILE" = full ]; then uv pip install --torch-backend cpu torch torchvision sentence-transformers==6.3.0 langchain-ollama==1.2.0; fi
ENV PATH="/app/.venv/bin:$PATH" TESSDATA_PREFIX=/usr/share/tesseract-ocr/5/tessdata
COPY src ./src
COPY maintidoc_ui.py ./
CMD ["uvicorn","src.maintidoc:app","--host","0.0.0.0"]
