FROM python:3.12-slim

WORKDIR /service
ENV PYTHONPATH=/service/src PYTHONUNBUFFERED=1

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
    && useradd --system --no-create-home appuser

COPY app ./app
COPY src ./src
COPY frontend ./frontend
COPY reports ./reports
COPY params.yaml ./

USER appuser
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
