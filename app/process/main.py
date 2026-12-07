"""POST /api/v1/process – Bauwerk-Datei rein, alles für Vorschau und 3D raus (ein ZIP).

Inhalt des ZIPs:
- info.json          Kennzahlen (Maße, Blöcke, Materialien), gewählte Ansicht, Modellgröße
- thumbnail.webp     Vorschaubild 16:10, transparenter Hintergrund
- model.glb          3D-Modell (KHR_mesh_quantization, Einheit = 1 Block)
- views/*.webp       weitere Ansichten (vier Seiten + Schnitte von oben), Liste in info.json → views
- converted.litematic  nur bei .schem/.schematic: dieselbe Datei als Litematica

Fehler als JSON mit `code`, damit Aufrufer passend reagieren können:
413 too_large · 415 unsupported · 422 invalid · 503 busy · 500 failed
"""
from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import time
import zipfile

from fastapi import APIRouter, File, Query, UploadFile
from fastapi.responses import JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from app.minecraft import bundle, info, litematic_writer, mesh, render, structure

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Process"])

MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(25 * 1024 * 1024)))
CONCURRENCY = max(1, int(os.getenv("PROCESS_CONCURRENCY", "1")))
QUEUE_TIMEOUT = float(os.getenv("PROCESS_QUEUE_TIMEOUT", "120"))
_SLOTS = asyncio.Semaphore(CONCURRENCY)


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"code": code, "detail": message})


def _views(model) -> list:
    """Zusatzansichten sind Beiwerk: Fehler hier dürfen die Vorschau nicht verhindern."""
    if os.getenv("RENDER_VIEWS", "1") == "0":
        return []
    try:
        return render.render_views(model)
    except Exception:
        logger.exception("Zusatzansichten fehlgeschlagen")
        return []


def _process(data: bytes, filename: str, want_converted: bool) -> bytes:
    started = time.monotonic()
    timings: dict[str, float] = {}

    def step(name, fn, *args):
        t = time.monotonic()
        result = fn(*args)
        timings[name] = round(time.monotonic() - t, 2)
        return result

    step("assets", bundle.ensure)  # direkt nach dem Start: kurz aufs Paket warten statt einzeln nachzuladen
    build = step("load", structure.load, data, filename)
    model = step("mesh", mesh.build_mesh, build)
    title = build.name or os.path.splitext(filename)[0]
    glb = step("glb", mesh.to_glb, model, title)
    thumbnail, yaw = step("render", render.render_thumbnail, model)
    views = step("views", _views, model)
    details = step("info", info.describe, build)
    converted = None
    if want_converted and build.source_format != "litematic":
        converted = step("convert", litematic_writer.to_litematic, build, title)
    details.update({
        "view": {"yaw": yaw},
        "views": [meta for meta, _ in views],
        "model": {"quads": model.quad_count, "bytes": len(glb)},
        "converted": converted is not None,
        "seconds": round(time.monotonic() - started, 2),
        "timings": timings,
    })
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as zf:
        zf.writestr("info.json", json.dumps(details, ensure_ascii=False), compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("thumbnail.webp", thumbnail, compress_type=zipfile.ZIP_STORED)
        for meta, data in views:
            zf.writestr(meta["file"], data, compress_type=zipfile.ZIP_STORED)
        # schnellste Stufe: 0,2 s statt 1 s bei ~6 % mehr Daten (die API packt fürs Speichern ohnehin neu)
        zf.writestr("model.glb", glb, compress_type=zipfile.ZIP_DEFLATED, compresslevel=1)
        if converted is not None:
            zf.writestr("converted.litematic", converted, compress_type=zipfile.ZIP_STORED)  # schon gzip
    logger.info("process %s: %d blocks, %d quads, %.2fs %s", filename, build.block_count, model.quad_count,
                time.monotonic() - started, timings)
    return out.getvalue()


async def _read_limited(upload: UploadFile) -> bytes | None:
    chunks, total = [], 0
    while chunk := await upload.read(1024 * 1024):
        total += len(chunk)
        if total > MAX_UPLOAD_BYTES:
            return None
        chunks.append(chunk)
    return b"".join(chunks)


@router.post("/api/v1/process")
async def process(
    file: UploadFile = File(...),
    converted: bool = Query(True, description="bei .schem/.schematic zusätzlich converted.litematic"),
):
    filename = os.path.basename(file.filename or "")
    if not filename.lower().endswith(structure.EXTENSIONS):
        return _error(415, "unsupported", "Nur .litematic, .schem und .schematic werden unterstützt.")
    data = await _read_limited(file)
    if data is None:
        return _error(413, "too_large", f"Die Datei ist größer als {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
    try:
        await asyncio.wait_for(_SLOTS.acquire(), timeout=QUEUE_TIMEOUT)
    except asyncio.TimeoutError:
        return _error(503, "busy", "Gerade sind zu viele Dateien in Arbeit. Bitte später erneut versuchen.")
    try:
        payload = await run_in_threadpool(_process, data, filename, converted)
    except structure.TooLarge as exc:
        return _error(413, "too_large", str(exc))
    except structure.UnsupportedFormat as exc:
        return _error(415, "unsupported", str(exc))
    except (structure.StructureError, ValueError) as exc:
        return _error(422, "invalid", str(exc))
    except Exception:
        logger.exception("process %s failed", filename)
        return _error(500, "failed", "Die Datei konnte nicht verarbeitet werden.")
    finally:
        _SLOTS.release()
    return Response(content=payload, media_type="application/zip",
                    headers={"Content-Disposition": 'attachment; filename="preview.zip"'})
