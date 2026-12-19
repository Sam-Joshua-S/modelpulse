# Backend production image for ModelPulse (includes OCR support)
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends     tesseract-ocr poppler-utils     && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY backend/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/modelpulse ./modelpulse

ENV MODELPULSE_DATA_DIR=/data
VOLUME ["/data"]
EXPOSE 8000

CMD ["uvicorn", "modelpulse.api:app", "--host", "0.0.0.0", "--port", "8000"]
