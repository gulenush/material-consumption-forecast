
FROM python:3.11-slim

WORKDIR /app

COPY requirements-app.txt .

RUN pip install --no-cache-dir -r requirements-app.txt

COPY app ./app
COPY models ./models
COPY tests ./tests

ENV PYTHONUNBUFFERED=1

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
