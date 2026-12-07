FROM python:3.11-slim

# OpenGL ohne Bildschirm (Mesa llvmpipe) für die Vorschaubilder:
# libegl1 + libegl-mesa0 (EGL), libgl1-mesa-dri (Software-Treiber), libgl1 (libGL.so.1 – lädt moderngl/glcontext;
# fehlt es, scheitert jedes Vorschaubild mit „Kein OpenGL-Gerät verfügbar“)
RUN apt update && apt install -y --no-install-recommends curl iputils-ping gcc libffi-dev libegl1 libegl-mesa0 libgl1-mesa-dri libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Prüfung: OpenGL-Kontext für die Vorschaubilder lässt sich anlegen (Ergebnis steht im Build-Log)
RUN python -c "from app.minecraft import render; render._context().release(); print('OpenGL für Vorschaubilder: OK')" \
    || echo "WARNUNG: OpenGL für Vorschaubilder nicht verfügbar – /api/v1/process wird mit 500 scheitern"

RUN mkdir -p /app/data

RUN python .api/build.py || true

ENV PYTHONUNBUFFERED=1

EXPOSE 8000

CMD ["sh", "-c", "uvicorn api:app --host 0.0.0.0 --port 8000 --workers ${UVICORN_WORKERS:-2} --timeout-keep-alive 75 --backlog 4096"]
