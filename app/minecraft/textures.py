"""Resolve Minecraft block face textures directly from the assets API.

Übernommen aus api.clan-img.net/src/app/immomarkt/block_textures.py. For each block ID it:
1) fetches blockstate/model JSON for the configured Minecraft version,
2) resolves per-face texture references,
3) downloads only the needed block/item PNGs for the current conversion.

Downloads are cached on disk (ASSET_CACHE_DIR, Volume in Coolify), so a restart does not refetch
everything from GitHub. A missing file is not cached on disk (may be a temporary network error).

Default version is 1.21.11 (override with MINECRAFT_VERSION).
"""
from __future__ import annotations

import logging
import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import requests
from PIL import Image

logger = logging.getLogger(__name__)

MC_VERSION = os.getenv("MINECRAFT_VERSION", "1.21.11")
ASSETS_BASE = os.getenv(
    "MINECRAFT_ASSETS_BASE",
    "https://raw.githubusercontent.com/InventivetalentDev/minecraft-assets",
)
TILE = 16
HTTP_TIMEOUT = 8.0
USER_AGENT = "clanimg-prismarine/1.0 (+https://clan-img.net)"
ASSET_CACHE_DIR = Path(os.getenv("ASSET_CACHE_DIR", "/app/data/mc-assets")) / MC_VERSION


def _disk_path(kind: str, rel: str, ext: str) -> Path:
    safe = rel.replace("..", "_").strip("/")
    return ASSET_CACHE_DIR / kind / f"{safe}.{ext}"


def _disk_read(kind: str, rel: str, ext: str) -> bytes | None:
    try:
        return _disk_path(kind, rel, ext).read_bytes()
    except OSError:
        return None


def _disk_write(kind: str, rel: str, ext: str, data: bytes) -> None:
    path = _disk_path(kind, rel, ext)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
    except OSError as exc:
        logger.debug("asset cache write failed %s (%s)", path, exc)
def _known_missing(kind: str, rel: str, ext: str) -> bool:
    """404 merken: Kandidaten, die es in dieser Version nicht gibt, nicht bei jedem Auftrag neu anfragen.
    Liegt das vollständige Asset-Paket vor (bundle.py), fehlt alles, was nicht auf der Platte ist – kein Netz."""
    from app.minecraft import bundle

    if bundle.complete():
        return True
    return _disk_path(kind, rel, ext + ".missing").exists()


def _mark_missing(kind: str, rel: str, ext: str) -> None:
    _disk_write(kind, rel, ext + ".missing", b"")


PARALLEL_DOWNLOADS = 16

# Face directions. Must match litematic_to_glb._DIRECTIONS.
DIR_PX = (1, 0, 0)
DIR_NX = (-1, 0, 0)
DIR_PY = (0, 1, 0)
DIR_NY = (0, -1, 0)
DIR_PZ = (0, 0, 1)
DIR_NZ = (0, 0, -1)
ALL_FACES: tuple[tuple[int, int, int], ...] = (
    DIR_PX,
    DIR_NX,
    DIR_PY,
    DIR_NY,
    DIR_PZ,
    DIR_NZ,
)

_MODEL_FACE_TO_DIR: dict[str, tuple[int, int, int]] = {
    "east": DIR_PX,
    "west": DIR_NX,
    "up": DIR_PY,
    "down": DIR_NY,
    "south": DIR_PZ,
    "north": DIR_NZ,
}

_HTTP = requests.Session()
_HTTP.headers.update({"User-Agent": USER_AGENT})

_LOCK = threading.Lock()
_JSON_CACHE: dict[str, dict[str, Any] | None] = {}
_MODEL_CACHE: dict[str, dict[str, Any] | None] = {}
_BLOCK_FACE_CACHE: dict[str, dict[tuple[int, int, int], str]] = {}
_BLOCK_IS_FULL_CUBE_CACHE: dict[str, bool] = {}
ModelQuad = tuple[
    tuple[tuple[float, float, float], ...],
    tuple[tuple[float, float], ...],
    tuple[int, int, int] | None,
    str,
]
_BLOCK_QUAD_CACHE: dict[str, list[ModelQuad]] = {}
_TEXTURE_CACHE: dict[str, Image.Image | None] = {}

_GRASS_TINT = (127, 178, 56)
_FOLIAGE_TINT = (104, 171, 63)
_WATER_TINT = (64, 96, 255)


def _name_only(block_id: str) -> str:
    s = block_id.split(":", 1)[-1]
    s = s.split("[", 1)[0]
    return s.strip().lower()


def _block_state(block_id: str) -> dict[str, str]:
    if "[" not in block_id:
        return {}
    raw = block_id.split("[", 1)[1].rstrip("]")
    out: dict[str, str] = {}
    for part in raw.split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def _all_same(tex: str) -> dict[tuple[int, int, int], str]:
    return {face: tex for face in ALL_FACES}


def _asset_url(kind: str, rel_path: str, ext: str) -> str:
    return f"{ASSETS_BASE}/{MC_VERSION}/assets/minecraft/{kind}/{rel_path}.{ext}"


def _normalize_model_name(name: str) -> str:
    n = str(name).strip()
    if n.startswith("minecraft:"):
        n = n.split(":", 1)[1]
    n = n.lstrip("/")
    if n.endswith(".json"):
        n = n[:-5]
    if n.startswith("models/"):
        n = n[len("models/"):]
    return n


def _extract_tint_suffix(raw: str) -> tuple[str, str | None]:
    if "|t" not in raw:
        return raw, None
    base, suffix = raw.rsplit("|t", 1)
    if len(suffix) != 6:
        return raw, None
    try:
        int(suffix, 16)
    except Exception:
        return raw, None
    return base, suffix.lower()


def _normalize_texture_name(name: str) -> str:
    raw = str(name).strip()
    raw, tint_hex = _extract_tint_suffix(raw)
    t = raw
    if t.startswith("minecraft:"):
        t = t.split(":", 1)[1]
    if t.startswith("textures/"):
        t = t[len("textures/"):]
    if t.endswith(".png"):
        t = t[:-4]
    t = t.strip("/")
    if "/" not in t:
        t = f"block/{t}"
    if tint_hex:
        return f"{t}|t{tint_hex}"
    return t


def _parse_texture_key(name: str) -> tuple[str, tuple[int, int, int] | None]:
    normalized = _normalize_texture_name(name)
    base, tint_hex = _extract_tint_suffix(normalized)
    if not tint_hex:
        return base, None
    return (
        base,
        (
            int(tint_hex[0:2], 16),
            int(tint_hex[2:4], 16),
            int(tint_hex[4:6], 16),
        ),
    )


def _compose_texture_key(base_tex: str, tint: tuple[int, int, int] | None) -> str:
    base = _normalize_texture_name(base_tex)
    if tint is None:
        return base
    return f"{base}|t{tint[0]:02x}{tint[1]:02x}{tint[2]:02x}"


def _redstone_wire_tint(power: int) -> tuple[int, int, int]:
    p = max(0, min(15, int(power)))
    f = p / 15.0
    # Vanilla-like dust gradient: dark red at 0, bright red at 15.
    r = f * 0.6 + 0.4
    if p == 0:
        r = 0.3
    g = max(0.0, f * f * 0.7 - 0.5)
    b = max(0.0, f * f * 0.6 - 0.7)
    return (int(r * 255.0), int(g * 255.0), int(b * 255.0))


def _tint_for_block(block_id_or_name: str, tint_index: Any) -> tuple[int, int, int] | None:
    try:
        idx = int(tint_index)
    except Exception:
        return None
    if idx < 0:
        return None

    raw = str(block_id_or_name).strip().lower()
    state = _block_state(raw)
    name = _name_only(raw)

    if "redstone_wire" in name:
        try:
            power = int(state.get("power", "15"))
        except Exception:
            power = 15
        return _redstone_wire_tint(power)

    if "water" in name or "kelp" in name or "seagrass" in name:
        return _WATER_TINT
    if "leaves" in name or "vine" in name:
        return _FOLIAGE_TINT
    if (
        name in {"grass", "tall_grass", "fern", "large_fern", "short_grass"}
        or "grass_block" in name
    ):
        return _GRASS_TINT
    # Unknown tint-indexed blocks should not be forced to grass tint.
    return None


def _fetch_json(kind: str, rel_path: str) -> dict[str, Any] | None:
    rel = rel_path.strip().strip("/")
    key = f"{kind}:{rel}"
    with _LOCK:
        if key in _JSON_CACHE:
            return _JSON_CACHE[key]

    import json as _json

    data = None
    cached_raw = _disk_read(kind, rel, "json")
    if cached_raw is not None:
        try:
            data = _json.loads(cached_raw)
        except ValueError:
            data = None
    if data is None and not _known_missing(kind, rel, "json"):
        url = _asset_url(kind, rel, "json")
        try:
            resp = _HTTP.get(url, timeout=HTTP_TIMEOUT)
        except Exception as exc:
            logger.debug("block_textures: json GET failed %s (%s)", url, exc)
        else:
            if resp.status_code == 200:
                try:
                    data = resp.json()
                    _disk_write(kind, rel, "json", resp.content)
                except Exception:
                    data = None
            elif resp.status_code == 404:
                _mark_missing(kind, rel, "json")

    with _LOCK:
        _JSON_CACHE[key] = data
    return data


def _parse_variant_key(key: str) -> dict[str, str]:
    key = key.strip()
    if not key:
        return {}
    out: dict[str, str] = {}
    for part in key.split(","):
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def _normalize_model_entry(entry: Any) -> tuple[str, int, int] | None:
    if isinstance(entry, list):
        if not entry:
            return None
        # Variants can be weighted lists. Pick the highest-weight element.
        best = None
        best_weight = -1
        for item in entry:
            if not isinstance(item, dict):
                continue
            w = int(item.get("weight", 1))
            if w > best_weight:
                best = item
                best_weight = w
        entry = best
    if not isinstance(entry, dict):
        return None
    model = entry.get("model")
    if not model:
        return None
    x = int(entry.get("x", 0))
    y = int(entry.get("y", 0))
    return _normalize_model_name(str(model)), x, y


def _pick_variant_model(
    variants: dict[str, Any],
    state: dict[str, str],
) -> tuple[str, int, int] | None:
    best_entry: Any = None
    best_score = -1

    for key, entry in variants.items():
        required = _parse_variant_key(key)
        if any(state.get(k) != v for k, v in required.items()):
            continue
        score = len(required)
        if score > best_score:
            best_score = score
            best_entry = entry

    if best_entry is None and "" in variants:
        best_entry = variants.get("")

    # Some block IDs in schematics omit default properties (e.g. grass_block
    # without snowy=false). If no strict match exists, use the first variant
    # as deterministic fallback instead of dropping to a flat texture.
    if best_entry is None:
        for entry in variants.values():
            best_entry = entry
            break

    return _normalize_model_entry(best_entry)


def _when_matches(when_obj: Any, state: dict[str, str]) -> bool:
    if when_obj is None:
        return True
    if not isinstance(when_obj, dict):
        return True

    if "OR" in when_obj:
        options = when_obj.get("OR")
        if isinstance(options, list):
            return any(_when_matches(item, state) for item in options)
        return _when_matches(options, state)

    if "AND" in when_obj:
        options = when_obj.get("AND")
        if isinstance(options, list):
            return all(_when_matches(item, state) for item in options)
        return _when_matches(options, state)

    for key, expected in when_obj.items():
        actual = state.get(key)
        if actual is None:
            return False
        expected_values = [x.strip() for x in str(expected).split("|")]
        if actual not in expected_values:
            return False
    return True


def _pick_models_for_state(
    blockstate_json: dict[str, Any],
    state: dict[str, str],
) -> list[tuple[str, int, int]]:
    models: list[tuple[str, int, int]] = []

    variants = blockstate_json.get("variants")
    if isinstance(variants, dict):
        picked = _pick_variant_model(variants, state)
        if picked is not None:
            models.append(picked)

    multipart = blockstate_json.get("multipart")
    if isinstance(multipart, list):
        for part in multipart:
            if not isinstance(part, dict):
                continue
            if not _when_matches(part.get("when"), state):
                continue
            apply = part.get("apply")
            if isinstance(apply, list):
                for entry in apply:
                    norm = _normalize_model_entry(entry)
                    if norm is not None:
                        models.append(norm)
            else:
                norm = _normalize_model_entry(apply)
                if norm is not None:
                    models.append(norm)

    return models


def _resolve_model(model_name: str) -> dict[str, Any] | None:
    key = _normalize_model_name(model_name)
    with _LOCK:
        if key in _MODEL_CACHE:
            return _MODEL_CACHE[key]

    data = _fetch_json("models", key)
    if not isinstance(data, dict):
        with _LOCK:
            _MODEL_CACHE[key] = None
        return None

    textures: dict[str, str] = {}
    elements: list[dict[str, Any]] | None = None

    parent_name = data.get("parent")
    if parent_name:
        parent = _resolve_model(str(parent_name))
        if isinstance(parent, dict):
            textures.update(parent.get("textures", {}))
            if isinstance(parent.get("elements"), list):
                elements = parent["elements"]

    child_textures = data.get("textures")
    if isinstance(child_textures, dict):
        textures.update({str(k): str(v) for k, v in child_textures.items()})

    if isinstance(data.get("elements"), list):
        elements = data["elements"]

    resolved = {
        "textures": textures,
        "elements": elements or [],
    }

    with _LOCK:
        _MODEL_CACHE[key] = resolved
    return resolved


def _resolve_texture_ref(ref: Any, textures: dict[str, str]) -> str | None:
    if ref is None:
        return None
    current = str(ref)
    seen: set[str] = set()

    while current.startswith("#"):
        key = current[1:]
        if key in seen:
            return None
        seen.add(key)
        nxt = textures.get(key)
        if not nxt:
            return None
        current = str(nxt)

    return _normalize_texture_name(current)


def _vec3(values: Any) -> tuple[float, float, float]:
    if not isinstance(values, (list, tuple)) or len(values) != 3:
        return (0.0, 0.0, 0.0)
    try:
        return (float(values[0]), float(values[1]), float(values[2]))
    except Exception:
        return (0.0, 0.0, 0.0)


def _touches_boundary(
    model_face: str,
    frm: tuple[float, float, float],
    to: tuple[float, float, float],
) -> bool:
    eps = 1e-6
    if model_face == "east":
        return abs(to[0] - 16.0) <= eps
    if model_face == "west":
        return abs(frm[0] - 0.0) <= eps
    if model_face == "up":
        return abs(to[1] - 16.0) <= eps
    if model_face == "down":
        return abs(frm[1] - 0.0) <= eps
    if model_face == "south":
        return abs(to[2] - 16.0) <= eps
    if model_face == "north":
        return abs(frm[2] - 0.0) <= eps
    return False


def _face_area(
    model_face: str,
    frm: tuple[float, float, float],
    to: tuple[float, float, float],
) -> float:
    dx = max(0.0, to[0] - frm[0])
    dy = max(0.0, to[1] - frm[1])
    dz = max(0.0, to[2] - frm[2])
    if model_face in ("east", "west"):
        return dy * dz
    if model_face in ("up", "down"):
        return dx * dz
    return dx * dy


def _model_faces_from_elements(model_json: dict[str, Any], block_name: str) -> dict[str, str]:
    textures = model_json.get("textures", {})
    elements = model_json.get("elements", [])
    if not isinstance(textures, dict) or not isinstance(elements, list):
        return {}

    out: dict[str, str] = {}
    for model_face in _MODEL_FACE_TO_DIR:
        best_tex: str | None = None
        best_area = -1.0

        for element in elements:
            if not isinstance(element, dict):
                continue
            frm = _vec3(element.get("from"))
            to = _vec3(element.get("to"))
            if not _touches_boundary(model_face, frm, to):
                continue

            faces_obj = element.get("faces")
            if not isinstance(faces_obj, dict):
                continue

            face_obj = faces_obj.get(model_face)
            if not isinstance(face_obj, dict):
                continue

            tex = _resolve_texture_ref(face_obj.get("texture"), textures)
            if not tex:
                continue
            tex = _compose_texture_key(tex, _tint_for_block(block_name, face_obj.get("tintindex")))

            area = _face_area(model_face, frm, to)
            if area > best_area:
                best_area = area
                best_tex = tex

        if best_tex:
            out[model_face] = best_tex

    return out


def _first_texture(textures: dict[str, str], *keys: str) -> str | None:
    for key in keys:
        if key in textures:
            tex = _resolve_texture_ref(textures[key], textures)
            if tex:
                return tex
    return None


def _model_faces_from_texture_keys(model_json: dict[str, Any], block_name: str) -> dict[str, str]:
    _ = block_name
    textures = model_json.get("textures", {})
    if not isinstance(textures, dict):
        return {}

    all_tex = _first_texture(textures, "all", "particle")
    side_tex = _first_texture(textures, "side")
    top_tex = _first_texture(textures, "top", "up")
    bottom_tex = _first_texture(textures, "bottom", "down")
    end_tex = _first_texture(textures, "end")

    out = {
        "east": _first_texture(textures, "east") or side_tex or all_tex,
        "west": _first_texture(textures, "west") or side_tex or all_tex,
        "north": _first_texture(textures, "north", "front") or side_tex or all_tex,
        "south": _first_texture(textures, "south", "back") or side_tex or all_tex,
        "up": top_tex or end_tex or all_tex,
        "down": bottom_tex or end_tex or all_tex,
    }
    return {k: v for k, v in out.items() if v}


def _rot_x(v: tuple[int, int, int]) -> tuple[int, int, int]:
    # x=90 rotates UP to FRONT (North, -Z)
    return (v[0], -v[2], v[1])

def _rot_y(v: tuple[int, int, int]) -> tuple[int, int, int]:
    # y=90 clockwise: North (-Z) to East (+X), East (+X) to South (+Z), South (+Z) to West (-X), West (-X) to North (-Z)
    return (-v[2], v[1], v[0])


def _rot_steps(deg: int) -> int:
    d = int(deg) % 360
    if d % 90 != 0:
        # Minecraft block model rotations are expected to be multiples of 90.
        d = (round(d / 90.0) * 90) % 360
    return (d // 90) % 4


def _rotate_dir(direction: tuple[int, int, int], x_deg: int, y_deg: int) -> tuple[int, int, int]:
    out = direction
    for _ in range(_rot_steps(x_deg)):
        out = _rot_x(out)
    for _ in range(_rot_steps(y_deg)):
        out = _rot_y(out)
    return out


def _direction_map_for_model(
    model_json: dict[str, Any],
    x_rot: int,
    y_rot: int,
    block_id_or_name: str,
) -> dict[tuple[int, int, int], str]:
    model_faces = _model_faces_from_elements(model_json, block_id_or_name)
    if not model_faces:
        model_faces = _model_faces_from_texture_keys(model_json, block_id_or_name)

    out: dict[tuple[int, int, int], str] = {}
    for model_face, tex in model_faces.items():
        base_dir = _MODEL_FACE_TO_DIR.get(model_face)
        if base_dir is None:
            continue
        out[_rotate_dir(base_dir, x_rot, y_rot)] = tex
    return out


def face_textures(block_id: str) -> dict[tuple[int, int, int], str]:
    with _LOCK:
        cached = _BLOCK_FACE_CACHE.get(block_id)
    if cached is not None:
        return cached

    block_name = _name_only(block_id)
    state = _block_state(block_id)

    blockstate_json = _fetch_json("blockstates", block_name)
    if not isinstance(blockstate_json, dict):
        resolved = _all_same(_normalize_texture_name(block_name))
        with _LOCK:
            _BLOCK_FACE_CACHE[block_id] = resolved
        return resolved

    model_entries = _pick_models_for_state(blockstate_json, state)
    merged: dict[tuple[int, int, int], str] = {}

    for model_name, x_rot, y_rot in model_entries:
        model_json = _resolve_model(model_name)
        if not isinstance(model_json, dict):
            continue
        face_map = _direction_map_for_model(model_json, x_rot, y_rot, block_id)
        for face, tex in face_map.items():
            # Keep the first concrete face mapping. Multipart overlays are ignored.
            merged.setdefault(face, tex)

    if not merged:
        resolved = _all_same(_normalize_texture_name(block_name))
    else:
        fallback_tex = next(iter(merged.values()))
        resolved = {face: merged.get(face, fallback_tex) for face in ALL_FACES}

    with _LOCK:
        _BLOCK_FACE_CACHE[block_id] = resolved
    return resolved


def _is_full_cube_model(model_json: dict[str, Any]) -> bool:
    elements = model_json.get("elements")
    if not isinstance(elements, list) or not elements:
        return False

    eps = 1e-6
    for element in elements:
        if not isinstance(element, dict):
            return False
        if element.get("rotation") is not None:
            return False

        frm = _vec3(element.get("from"))
        to = _vec3(element.get("to"))
        if (
            abs(frm[0] - 0.0) > eps
            or abs(frm[1] - 0.0) > eps
            or abs(frm[2] - 0.0) > eps
            or abs(to[0] - 16.0) > eps
            or abs(to[1] - 16.0) > eps
            or abs(to[2] - 16.0) > eps
        ):
            return False
    return True


# Simple name-based check for blocks whose textures genuinely rely on the
# alpha channel (cutout transparency) - glass, leaves, etc. Everything else
# is treated as fully opaque, even though every fetched/generated tile is
# stored as an RGBA PNG regardless (opaque tiles just have alpha=255
# throughout) - that RGBA-ness is NOT itself a signal of real transparency,
# see the alphaMode decision in litematic_to_glb.py that consumes this.
_TRANSPARENT_NAME_HINTS = (
    "glass",
    "leaves",
    "vine",
    "ice",
    "cobweb",
    "web",
    "iron_bars",
    "chain",
    "scaffolding",
    "tripwire",
)


def is_transparent_block(block_id: str) -> bool:
    name = _name_only(block_id)
    return any(hint in name for hint in _TRANSPARENT_NAME_HINTS)


def is_full_cube_block(block_id: str) -> bool:
    with _LOCK:
        cached = _BLOCK_IS_FULL_CUBE_CACHE.get(block_id)
    if cached is not None:
        return cached

    block_name = _name_only(block_id)
    state = _block_state(block_id)
    blockstate_json = _fetch_json("blockstates", block_name)

    if not isinstance(blockstate_json, dict):
        result = True
    else:
        model_entries = _pick_models_for_state(blockstate_json, state)
        if not model_entries:
            result = True
        else:
            result = True
            for model_name, _x_rot, _y_rot in model_entries:
                if _x_rot != 0 or _y_rot != 0:
                    result = False
                    break
                model_json = _resolve_model(model_name)
                if not isinstance(model_json, dict) or not _is_full_cube_model(model_json):
                    result = False
                    break

    with _LOCK:
        _BLOCK_IS_FULL_CUBE_CACHE[block_id] = result
    return result


def _rotate_point(point: tuple[float, float, float], x_deg: int, y_deg: int) -> tuple[float, float, float]:
    px, py, pz = point
    px -= 0.5
    py -= 0.5
    pz -= 0.5

    for _ in range(_rot_steps(x_deg)):
        py, pz = -pz, py
    for _ in range(_rot_steps(y_deg)):
        # y=90 clockwise: North (-Z) to East (+X), East (+X) to South (+Z), South (+Z) to West (-X), West (-X) to North (-Z)
        # So Z moves to X, -Z moves to -X, X moves to -Z? No:
        # If z = -1 (North), x' = (+1), so x' = -z.
        # If x = 1 (East), z' = (+1), so z' = x.
        px, pz = -pz, px

    return (px + 0.5, py + 0.5, pz + 0.5)


def _apply_element_rotation(
    point: tuple[float, float, float],
    rotation: Any,
) -> tuple[float, float, float]:
    if not isinstance(rotation, dict):
        return point

    axis = str(rotation.get("axis", "")).lower()
    if axis not in {"x", "y", "z"}:
        return point

    try:
        angle = float(rotation.get("angle", 0.0))
    except Exception:
        return point
    if abs(angle) < 1e-6:
        return point

    origin_raw = rotation.get("origin")
    if isinstance(origin_raw, (list, tuple)) and len(origin_raw) == 3:
        try:
            ox = float(origin_raw[0]) / 16.0
            oy = float(origin_raw[1]) / 16.0
            oz = float(origin_raw[2]) / 16.0
        except Exception:
            ox, oy, oz = 0.5, 0.5, 0.5
    else:
        ox, oy, oz = 0.5, 0.5, 0.5

    px, py, pz = point
    px -= ox
    py -= oy
    pz -= oz

    theta = math.radians(angle)
    c = math.cos(theta)
    s = math.sin(theta)

    if axis == "x":
        py, pz = py * c - pz * s, py * s + pz * c
    elif axis == "y":
        # Matches our block-state y-rotation convention used by _rotate_point.
        px, pz = px * c + pz * s, -px * s + pz * c
    else:  # axis == "z"
        px, py = px * c - py * s, px * s + py * c

    return (px + ox, py + oy, pz + oz)


def _face_quad_vertices(
    frm: tuple[float, float, float],
    to: tuple[float, float, float],
    model_face: str,
) -> tuple[tuple[float, float, float], ...]:
    x0, y0, z0 = frm[0] / 16.0, frm[1] / 16.0, frm[2] / 16.0
    x1, y1, z1 = to[0] / 16.0, to[1] / 16.0, to[2] / 16.0

    if model_face == "east":
        # BL, BR, TR, TL when viewed from +X (right=-Z, up=+Y)
        return ((x1, y0, z1), (x1, y0, z0), (x1, y1, z0), (x1, y1, z1))
    if model_face == "west":
        # BL, BR, TR, TL when viewed from -X (right=+Z, up=+Y)
        return ((x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0))
    if model_face == "up":
        return ((x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1))
    if model_face == "down":
        return ((x0, y0, z1), (x1, y0, z1), (x1, y0, z0), (x0, y0, z0))
    if model_face == "south":
        return ((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1))
    # north
    return ((x1, y0, z0), (x0, y0, z0), (x0, y1, z0), (x1, y1, z0))


def _face_local_uv_corners(face_obj: dict[str, Any]) -> tuple[tuple[float, float], ...]:
    # Minecraft face UVs are in [0..16] with top-left origin.
    raw_uv = face_obj.get("uv")
    if isinstance(raw_uv, (list, tuple)) and len(raw_uv) == 4:
        try:
            u0 = float(raw_uv[0])
            v0 = float(raw_uv[1])
            u1 = float(raw_uv[2])
            v1 = float(raw_uv[3])
        except Exception:
            u0, v0, u1, v1 = 0.0, 0.0, 16.0, 16.0
    else:
        u0, v0, u1, v1 = 0.0, 0.0, 16.0, 16.0

    # Corner order A(top-left), B(top-right), C(bottom-right), D(bottom-left).
    corners_top = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]

    # Minecraft face rotation is clockwise in 90-degree steps.
    rot = int(face_obj.get("rotation", 0)) % 360
    if rot == 90:
        corners_top = [corners_top[3], corners_top[0], corners_top[1], corners_top[2]]
    elif rot == 180:
        corners_top = [corners_top[2], corners_top[3], corners_top[0], corners_top[1]]
    elif rot == 270:
        corners_top = [corners_top[1], corners_top[2], corners_top[3], corners_top[0]]

    # Convert to local tile UV space [0..1] with bottom-left origin.
    out: list[tuple[float, float]] = []
    for u, v in corners_top:
        lu = min(1.0, max(0.0, u / 16.0))
        lv = min(1.0, max(0.0, 1.0 - (v / 16.0)))
        out.append((lu, lv))
    return (out[0], out[1], out[2], out[3])


def block_model_quads(block_id: str) -> list[ModelQuad]:
    """Return rotated model quads for non-cuboid blocks.

    Each quad entry is: (local_verts_4, local_uvs_4, optional_cull_dir, texture_key).
    local_verts are in unit block space [0..1].
    """
    with _LOCK:
        cached = _BLOCK_QUAD_CACHE.get(block_id)
    if cached is not None:
        return cached

    if is_full_cube_block(block_id):
        with _LOCK:
            _BLOCK_QUAD_CACHE[block_id] = []
        return []

    block_name = _name_only(block_id)
    state = _block_state(block_id)
    blockstate_json = _fetch_json("blockstates", block_name)
    if not isinstance(blockstate_json, dict):
        with _LOCK:
            _BLOCK_QUAD_CACHE[block_id] = []
        return []

    model_entries = _pick_models_for_state(blockstate_json, state)
    out: list[ModelQuad] = []

    for model_name, x_rot, y_rot in model_entries:
        model_json = _resolve_model(model_name)
        if not isinstance(model_json, dict):
            continue

        textures = model_json.get("textures")
        elements = model_json.get("elements")
        if not isinstance(textures, dict) or not isinstance(elements, list):
            continue

        for element in elements:
            if not isinstance(element, dict):
                continue
            frm = _vec3(element.get("from"))
            to = _vec3(element.get("to"))
            faces_obj = element.get("faces")
            if not isinstance(faces_obj, dict):
                continue

            for model_face, face_obj in faces_obj.items():
                if model_face not in _MODEL_FACE_TO_DIR or not isinstance(face_obj, dict):
                    continue

                tex = _resolve_texture_ref(face_obj.get("texture"), textures)
                if not tex:
                    continue

                tex_key = _compose_texture_key(
                    tex,
                    _tint_for_block(block_id, face_obj.get("tintindex")),
                )
                base_quad = _face_quad_vertices(frm, to, model_face)
                element_rotation = element.get("rotation")
                quad = tuple(
                    _rotate_point(_apply_element_rotation(p, element_rotation), x_rot, y_rot)
                    for p in base_quad
                )
                local_uvs = _face_local_uv_corners(face_obj)

                cull_dir: tuple[int, int, int] | None = None
                cullface = face_obj.get("cullface")
                if isinstance(cullface, str):
                    cull_src = _MODEL_FACE_TO_DIR.get(cullface)
                    if cull_src is not None:
                        cull_dir = _rotate_dir(cull_src, x_rot, y_rot)

                out.append((quad, local_uvs, cull_dir, tex_key))

    with _LOCK:
        _BLOCK_QUAD_CACHE[block_id] = out
    return out


def _texture_candidates(tex_name: str) -> list[str]:
    tex, _ = _parse_texture_key(tex_name)
    candidates: list[str] = [tex]

    if tex.startswith("block/"):
        rest = tex.split("/", 1)[1]
        candidates.append(f"item/{rest}")
    elif tex.startswith("item/"):
        rest = tex.split("/", 1)[1]
        candidates.append(f"block/{rest}")
    else:
        candidates.extend([f"block/{tex}", f"item/{tex}"])

    # Preserve order, remove duplicates.
    deduped: list[str] = []
    seen: set[str] = set()
    for item in candidates:
        if item not in seen:
            seen.add(item)
            deduped.append(item)
    return deduped


def _normalize_tile(img: Image.Image) -> Image.Image:
    if img.size == (TILE, TILE):
        return img
    w, h = img.size
    if w == TILE and h > TILE:
        return img.crop((0, 0, TILE, TILE))
    return img.resize((TILE, TILE), Image.NEAREST)


def _apply_tint_to_image(img: Image.Image, tint: tuple[int, int, int]) -> Image.Image:
    arr = np.array(img, dtype=np.uint16, copy=True)
    arr[..., 0] = (arr[..., 0] * tint[0]) // 255
    arr[..., 1] = (arr[..., 1] * tint[1]) // 255
    arr[..., 2] = (arr[..., 2] * tint[2]) // 255
    return Image.fromarray(arr.astype(np.uint8), mode="RGBA")


def _fallback_rgb_for_texture(
    tex_key: str,
    fallback_color: dict[str, tuple[int, int, int]],
) -> tuple[int, int, int]:
    base_tex, _ = _parse_texture_key(tex_key)
    short = base_tex.rsplit("/", 1)[-1].lower()

    candidates: list[str] = [tex_key, base_tex, short]

    for suffix in (
        "_top",
        "_bottom",
        "_side",
        "_front",
        "_back",
        "_end",
        "_inner",
        "_outer",
    ):
        if short.endswith(suffix):
            candidates.append(short[: -len(suffix)])

    parts = short.split("_")
    for i in range(len(parts) - 1, 0, -1):
        candidates.append("_".join(parts[:i]))

    seen: set[str] = set()
    for key in candidates:
        if key in seen:
            continue
        seen.add(key)
        rgb = fallback_color.get(key)
        if rgb is not None:
            return rgb
    return (160, 160, 160)


def _fetch_texture(tex_name: str) -> Image.Image | None:
    key = _normalize_texture_name(tex_name)
    base_key, tint = _parse_texture_key(key)
    with _LOCK:
        if key in _TEXTURE_CACHE:
            return _TEXTURE_CACHE[key]

    with _LOCK:
        base_cached = _TEXTURE_CACHE.get(base_key)

    base_img = base_cached
    if base_cached is None:
        for rel in _texture_candidates(base_key):
            cached_png = _disk_read("textures", rel, "png")
            if cached_png is not None:
                try:
                    base_img = _normalize_tile(Image.open(BytesIO(cached_png)).convert("RGBA"))
                    break
                except Exception:
                    pass
            if _known_missing("textures", rel, "png"):
                continue
            url = _asset_url("textures", rel, "png")
            resp = None
            for _attempt in range(2):
                try:
                    resp = _HTTP.get(url, timeout=HTTP_TIMEOUT)
                except Exception as exc:
                    logger.debug("block_textures: texture GET failed %s (%s)", url, exc)
                    resp = None
                    continue
                if (resp.status_code == 200 and resp.content) or resp.status_code == 404:
                    break
            if resp is not None and resp.status_code == 404:
                _mark_missing("textures", rel, "png")
            if resp is None or resp.status_code != 200 or not resp.content:
                continue

            try:
                loaded = Image.open(BytesIO(resp.content)).convert("RGBA")
                base_img = _normalize_tile(loaded)
                _disk_write("textures", rel, "png", resp.content)
                break
            except Exception:
                continue

        if base_img is not None:
            with _LOCK:
                _TEXTURE_CACHE[base_key] = base_img

    img = base_img
    if base_img is not None and tint is not None:
        img = _apply_tint_to_image(base_img, tint)

    if img is not None:
        with _LOCK:
            _TEXTURE_CACHE[key] = img
    return img


def _prefetch_all(texture_names: Iterable[str]) -> None:
    to_fetch: list[str] = []
    with _LOCK:
        for tex in sorted(set(texture_names)):
            key = _normalize_texture_name(tex)
            if key not in _TEXTURE_CACHE:
                to_fetch.append(key)

    if not to_fetch:
        return

    logger.info(
        "block_textures: fetching %d textures from API for MC %s",
        len(to_fetch),
        MC_VERSION,
    )

    ok_count = 0
    with ThreadPoolExecutor(max_workers=PARALLEL_DOWNLOADS) as pool:
        futures = [pool.submit(_fetch_texture, tex) for tex in to_fetch]
        for fut in as_completed(futures):
            if fut.result() is not None:
                ok_count += 1

    logger.info("block_textures: fetch done - %d/%d available", ok_count, len(to_fetch))


def _solid_tile(rgb: tuple[int, int, int]) -> Image.Image:
    r, g, b = rgb
    arr = np.full((TILE, TILE, 4), [r, g, b, 255], dtype=np.uint8)
    for k in range(TILE):
        arr[k, k % TILE] = [
            max(0, r - 18),
            max(0, g - 18),
            max(0, b - 18),
            255,
        ]
    return Image.fromarray(arr, mode="RGBA")


def build_face_atlas(
    block_ids: Iterable[str],
    fallback_color: dict[str, tuple[int, int, int]],
    cache_dir: Path,
) -> tuple[
    Image.Image,
    dict[str, tuple[int, int]],
    dict[str, dict[tuple[int, int, int], str]],
    int,
    int,
]:
    """Build a per-face texture atlas from API assets.

    cache_dir is kept for signature compatibility and is intentionally unused.
    """
    _ = cache_dir

    block_face_map: dict[str, dict[tuple[int, int, int], str]] = {}
    all_textures: set[str] = set()
    for bid in block_ids:
        if not bid:
            continue
        faces = face_textures(bid)
        block_face_map[bid] = faces
        all_textures.update(faces.values())
        if not is_full_cube_block(bid):
            for _quad, _uvs, _cull_dir, tex in block_model_quads(bid):
                all_textures.add(tex)

    if not all_textures:
        all_textures = {"block/__empty__"}

    texture_names = sorted({_normalize_texture_name(t) for t in all_textures})
    real_textures = [t for t in texture_names if t != "block/__empty__"]
    _prefetch_all(real_textures)

    cols = max(1, math.ceil(math.sqrt(len(texture_names))))
    rows = max(1, math.ceil(len(texture_names) / cols))
    atlas = Image.new("RGBA", (cols * TILE, rows * TILE), (0, 0, 0, 255))
    slots: dict[str, tuple[int, int]] = {}

    fetched = 0
    fallback_used = 0

    for idx, tex in enumerate(texture_names):
        col = idx % cols
        row = idx // cols
        slots[tex] = (col, row)

        tile_img: Image.Image | None = None
        if tex != "block/__empty__":
            tile_img = _fetch_texture(tex)

        if tile_img is None:
            tile_img = _solid_tile(_fallback_rgb_for_texture(tex, fallback_color))
            fallback_used += 1
        else:
            fetched += 1

        atlas.paste(tile_img, (col * TILE, row * TILE))

    logger.info(
        "block_textures: atlas %dx%d tiles (%d textures, %d api, %d fallback)",
        cols,
        rows,
        len(texture_names),
        fetched,
        fallback_used,
    )
    return atlas, slots, block_face_map, cols, rows

def texture_tile(tex_name: str, fallback_rgb: tuple[int, int, int] = (160, 160, 160)) -> Image.Image:
    """16×16 RGBA-Kachel einer Textur (getönt wie im Spiel) – Fallback: einfarbige Kachel."""
    img = _fetch_texture(tex_name) if tex_name and tex_name != "block/__empty__" else None
    return img if img is not None else _solid_tile(fallback_rgb)


def prefetch_textures(texture_names: Iterable[str]) -> None:
    _prefetch_all([t for t in texture_names if t and t != "block/__empty__"])
