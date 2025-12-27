# Base image - multi-arch friendly
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1
WORKDIR /app

# system deps needed for image handling and optional conversion
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ffmpeg \
    libjpeg-dev \
    libturbojpeg0-dev \
    && rm -rf /var/lib/apt/lists/*

# copy requirements and app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . /app

# create dataset dir
RUN mkdir -p /app/datasets

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
