"""Alle Spieldateien einer Minecraft-Version auf einmal – offiziell von Mojang, statt Datei für Datei.

Vorher hat jedes Bauwerk mit neuen Blöcken deren Blockzustände, Modelle und Texturen einzeln nachgeladen
(GitHub-Spiegel, 8 s Timeout, 2 Versuche je Datei). Bei Drosselung wurden daraus Minuten je Auftrag.

Jetzt: beim Start einmal das Client-JAR der Version (≈ 30 MB, SHA-1 geprüft) laden und
`assets/minecraft/{blockstates,models,textures}` in den Asset-Cache entpacken, dazu die deutsche Sprachdatei
aus dem Asset-Index. Danach gilt: Was nicht auf der Platte liegt, gibt es in dieser Version nicht –
kein einziger Netzzugriff mehr während eines Auftrags. Schlägt das fehl, bleibt es beim bisherigen Nachladen.
"""
from __future__ import annotations

import fcntl
import hashlib
import logging
import os
import tempfile
import threading
import time
import zipfile
from pathlib import Path

import requests

from app.minecraft import textures

logger = logging.getLogger(__name__)

MANIFEST_URL = "https://piston-meta.mojang.com/mc/game/version_manifest_v2.json"
RESOURCES_URL = "https://resources.download.minecraft.net"
PREFIXES = ("assets/minecraft/blockstates/", "assets/minecraft/models/", "assets/minecraft/textures/")
LANG = "minecraft/lang/de_de.json"
TIMEOUT = 60

_lock = threading.Lock()
_complete = False


def _marker() -> Path:
    return textures.ASSET_CACHE_DIR / ".bundle-complete"


def complete() -> bool:
    """Liegt das vollständige Paket auf der Platte?"""
    global _complete
    if not _complete and _marker().exists():
        _complete = True
    return _complete


def _get(url: str) -> requests.Response:
    res = requests.get(url, timeout=TIMEOUT, headers={"User-Agent": textures.USER_AGENT})
    res.raise_for_status()
    return res


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def _install() -> None:
    started = time.monotonic()
    cache = textures.ASSET_CACHE_DIR
    manifest = _get(MANIFEST_URL).json()
    entry = next((v for v in manifest["versions"] if v["id"] == textures.MC_VERSION), None)
    if entry is None:
        raise RuntimeError(f"Minecraft {textures.MC_VERSION} steht nicht im Mojang-Manifest")
    version = _get(entry["url"]).json()
    client = version["downloads"]["client"]

    with tempfile.TemporaryFile() as jar:
        sha1 = hashlib.sha1()
        with requests.get(client["url"], timeout=TIMEOUT, stream=True,
                          headers={"User-Agent": textures.USER_AGENT}) as res:
            res.raise_for_status()
            for chunk in res.iter_content(1 << 20):
                sha1.update(chunk)
                jar.write(chunk)
        if sha1.hexdigest() != client["sha1"]:
            raise RuntimeError("Client-JAR: Prüfsumme stimmt nicht")
        jar.seek(0)
        count = 0
        with zipfile.ZipFile(jar) as zf:
            for name in zf.namelist():
                if name.endswith("/") or not name.startswith(PREFIXES):
                    continue
                _write(cache / name[len("assets/minecraft/"):], zf.read(name))
                count += 1

    index = _get(version["assetIndex"]["url"]).json()
    lang = index["objects"].get(LANG)
    if lang:
        h = lang["hash"]
        _write(cache / "lang" / "de_de.json", _get(f"{RESOURCES_URL}/{h[:2]}/{h}").content)

    # alte „gibt es nicht“-Marker vom Einzel-Nachladen sind jetzt überflüssig
    for stale in cache.rglob("*.missing"):
        stale.unlink(missing_ok=True)
    _write(_marker(), f"{textures.MC_VERSION} {client['sha1']}\n".encode())
    logger.info("Asset-Paket Minecraft %s: %d Dateien in %.1fs", textures.MC_VERSION, count, time.monotonic() - started)


def ensure() -> bool:
    """Paket einmalig installieren (prozess- und threadsicher). True = vollständig vorhanden."""
    if complete():
        return True
    with _lock:
        if complete():
            return True
        try:
            textures.ASSET_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            with open(textures.ASSET_CACHE_DIR / ".bundle.lock", "w") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)  # mehrere Uvicorn-Worker: nur einer lädt
                if not complete():
                    _install()
        except Exception as exc:  # Netz/Platte – dann eben wie bisher Datei für Datei
            logger.warning("Asset-Paket nicht verfügbar, lade einzeln nach: %r", exc)
            return False
        return complete()


def ensure_in_background() -> None:
    if os.getenv("ASSET_BUNDLE", "1") != "0":
        threading.Thread(target=ensure, name="asset-bundle", daemon=True).start()
