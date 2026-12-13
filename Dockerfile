FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN pip install --upgrade pip && \
    pip install fastapi uvicorn pydantic joblib numpy pandas scikit-learn httpx requests streamlit psycopg2-binary

COPY app/ ./app/
COPY web.py ./web.py
COPY models/ ./models/
COPY db/data.csv ./db/data.csv

EXPOSE 8000 8501

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
