FROM python:3.11-slim

# libegl1/libegl-mesa0/libgl1-mesa-dri: OpenGL ohne Bildschirm (Mesa llvmpipe) für die Vorschaubilder
RUN apt update && apt install -y --no-install-recommends curl iputils-ping gcc libffi-dev libegl1 libegl-mesa0 libgl1-mesa-dri \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN mkdir -p /app/data

RUN python .api/build.py || true

ENV PYTHONUNBUFFERED=1

EXPOSE 8000

CMD ["sh", "-c", "uvicorn api:app --host 0.0.0.0 --port 8000 --workers ${UVICORN_WORKERS:-2} --timeout-keep-alive 75 --backlog 4096"]
