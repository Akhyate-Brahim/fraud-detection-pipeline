# Base image
FROM python:3.11

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install dependencies first (better caching)
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY app ./app
COPY model ./model
COPY scripts ./scripts

# Build model artifact at image build time
ENV MODEL_PATH=/app/model/artifacts/model.joblib
RUN python model/train.py

EXPOSE 8000

ENV HOST=0.0.0.0 PORT=8000 LOG_LEVEL=info \
    MODEL_VERSION=v1 THRESHOLD=0.5 \
    DATABASE_URL=postgresql+psycopg2://app:app@db:5432/fraud

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
