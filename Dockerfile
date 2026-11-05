FROM python:3.12-slim

ENV PYTHONUTF8=1 \
    PYTHONIOENCODING=utf-8 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/user/.cache/huggingface \
    WEB_HOST=0.0.0.0 \
    WEB_PORT=7860 \
    LOG_UNKNOWN_UPLOADS=0 \
    ALLOW_FILE_ORIGIN=0 \
    ENABLE_OCR=0

RUN useradd -m -u 1000 user
WORKDIR /home/user/app

COPY --chown=user requirements-lock.txt .
RUN pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cpu

USER user
RUN python -c "from transformers import CLIPModel, CLIPProcessor; m='openai/clip-vit-base-patch32'; CLIPModel.from_pretrained(m); CLIPProcessor.from_pretrained(m); from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')"

COPY --chown=user . .
EXPOSE 7860
CMD ["python", "-m", "hcm_tourvqa.web_app"]
