# Backend production image for ModelPulse
FROM python:3.12-slim

WORKDIR /app

COPY backend/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/modelpulse ./modelpulse

ENV MODELPULSE_DATA_DIR=/data
VOLUME ["/data"]
EXPOSE 8000

CMD ["uvicorn", "modelpulse.api:app", "--host", "0.0.0.0", "--port", "8000"]
