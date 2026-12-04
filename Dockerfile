# Container for Hugging Face Spaces (Docker SDK) or any host. See docs/deploy.md.
# Build context: the folder made by `python scripts/build_space.py`.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 HF_HOME=/tmp/hf
WORKDIR /app

COPY requirements-app.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 \
 && pip install -r requirements-app.txt

COPY . .

# Hugging Face Spaces routes traffic to port 7860
EXPOSE 7860
CMD ["python", "-m", "streamlit", "run", "app/app.py", "--server.port=7860", "--server.address=0.0.0.0"]
