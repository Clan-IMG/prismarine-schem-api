"""`Structure` → texturiertes Dreiecksnetz → GLB.

- Nur sichtbare Flächen: eine Würfelseite entfällt, wenn daneben ein undurchsichtiger Vollblock steht
  (oder derselbe durchsichtige Block, z. B. Glas an Glas). Nachbarsuche vektorisiert über sortierte
  Positionsschlüssel (searchsorted) – kein dichtes 3D-Gitter, auch große Bauten bleiben im Speicher klein.
- Nicht-Würfel (Treppen, Zäune, Pflanzen …) kommen aus den Blockmodellen von `textures.block_model_quads`.
- GLB wird selbst geschrieben, kompakt mit KHR_mesh_quantization: Positionen als uint16 in 1/16 Block,
  UVs als normalisierte uint16. Ohne Normalen – three.js schattiert dann flach (genau richtig für Blöcke).
"""
from __future__ import annotations

import io
import json
import struct
from dataclasses import dataclass

import numpy as np
from PIL import Image

from app.minecraft import textures
from app.minecraft.colors import BLOCK_COLORS
from app.minecraft.structure import Structure

# Reihenfolge der Richtungen = Spalte in den Tabellen unten
DIRECTIONS: tuple[tuple[int, int, int], ...] = (
    (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1),
)
# Ecken je Würfelseite (gegen den Uhrzeigersinn von außen), passend zu den UV-Ecken (0,0) (1,0) (1,1) (0,1)
FACE_QUADS = np.array([
    [(1, 0, 1), (1, 0, 0), (1, 1, 0), (1, 1, 1)],
    [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)],
    [(0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1)],
    [(0, 0, 1), (1, 0, 1), (1, 0, 0), (0, 0, 0)],
    [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)],
    [(1, 0, 0), (0, 0, 0), (0, 1, 0), (1, 1, 0)],
], dtype=np.float32)
UNIT_UV = np.array([(0, 0), (1, 0), (1, 1), (0, 1)], dtype=np.float32)
QUANT = 16            # Positionen in 1/16 Block (Raster der Minecraft-Modelle)
MAX_QUANT_EXTENT = 65535 // QUANT


@dataclass
class Mesh:
    positions: np.ndarray      # (V, 3) float32, Blockkoordinaten ab 0
    uvs: np.ndarray            # (V, 2) float32, OpenGL-UV (v = 0 unten); beim GLB-Export gespiegelt
    indices: np.ndarray        # (F*3,) uint32
    face_dirs: np.ndarray      # (Q,) int8 Richtung je Viereck (0–5, −1 = schräg/Modell)
    atlas: Image.Image
    grid: tuple[int, int]      # Atlas-Kacheln (Spalten, Zeilen) – für Mipmaps je Kachel im Renderer
    alpha_mask: bool
    size: tuple[int, int, int]

    @property
    def quad_count(self) -> int:
        return int(self.positions.shape[0] // 4)


class _Lookup:
    """Nachbarschaft ohne dichtes Gitter: Schlüssel = linearer Index im um 1 erweiterten Quader."""

    def __init__(self, structure: Structure):
        w, h, l = structure.size
        self.sy, self.sx = l + 2, (h + 2) * (l + 2)
        p = structure.positions.astype(np.int64) + 1
        keys = p[:, 0] * self.sx + p[:, 1] * self.sy + p[:, 2]
        order = np.argsort(keys, kind="stable")
        self.keys = keys[order]
        self.states = structure.states[order]
        self.block_keys = keys

    def neighbour_states(self, direction: tuple[int, int, int], keys: np.ndarray) -> np.ndarray:
        dx, dy, dz = direction
        target = keys + (dx * self.sx + dy * self.sy + dz)
        idx = np.searchsorted(self.keys, target)
        idx = np.minimum(idx, self.keys.shape[0] - 1)
        found = self.keys[idx] == target
        return np.where(found, self.states[idx], -1)


def _tile_bounds(slots: dict[str, tuple[int, int]], cols: int, rows: int) -> dict[str, tuple[float, float, float, float]]:
    # kleiner Rand gegen Überlaufen in Nachbarkacheln
    inset = 0.5 / textures.TILE / max(cols, rows)
    out = {}
    for name, (col, row) in slots.items():
        out[name] = (col / cols + inset, (col + 1) / cols - inset, 1 - (row + 1) / rows + inset, 1 - row / rows - inset)
    return out


def _full_sides(palette: list[str], opaque_cube: np.ndarray, transparent: np.ndarray) -> np.ndarray:
    """Welche Seiten eines Blocks ganz und deckend geschlossen sind (Zustand × Richtung) – wie im Spiel:
    eine Fläche entfällt, wenn sie an eine solche Seite stößt. Vollblöcke: alle Seiten; Treppen z. B. unten
    und hinten (aus zwei Teilflächen zusammengesetzt), untere Stufen unten. Raster 1/16 Block."""
    out = np.zeros((len(palette) + 1, 6), dtype=bool)
    out[:-1][opaque_cube[:-1]] = True
    for s, state in enumerate(palette):
        if opaque_cube[s] or transparent[s]:
            continue
        cover = np.zeros((6, 16, 16), dtype=bool)
        for quad, _uvs, cull_dir, _tex in textures.block_model_quads(state):
            if cull_dir is None:
                continue
            d = DIRECTIONS.index(tuple(cull_dir))
            a = d // 2
            v = np.asarray(quad, dtype=np.float32)
            boundary = 1.0 if DIRECTIONS[d][a] > 0 else 0.0
            if not np.allclose(v[:, a], boundary, atol=1e-4):
                continue
            o0, o1 = [i for i in range(3) if i != a]
            lo = np.clip(np.rint(v[:, [o0, o1]].min(axis=0) * 16).astype(int), 0, 16)
            hi = np.clip(np.rint(v[:, [o0, o1]].max(axis=0) * 16).astype(int), 0, 16)
            cover[d, lo[0]:hi[0], lo[1]:hi[1]] = True
        out[s] = cover.reshape(6, -1).all(axis=1)
    return out


def build_mesh(structure: Structure) -> Mesh:
    palette = structure.palette
    count = len(palette)
    atlas, slots, face_map, cols, rows = textures.build_face_atlas(palette, BLOCK_COLORS, None)
    bounds = _tile_bounds(slots, cols, rows)
    fallback = next(iter(bounds.values()))

    def tile(name: str | None) -> tuple[float, float, float, float]:
        if not name:
            return fallback
        return bounds.get(name) or bounds.get(textures._normalize_texture_name(name)) or fallback

    is_cube = np.array([textures.is_full_cube_block(s) for s in palette] + [False], dtype=bool)
    transparent = np.array([textures.is_transparent_block(s) for s in palette] + [False], dtype=bool)
    opaque_cube = is_cube & ~transparent
    full_side = _full_sides(palette, opaque_cube, transparent)

    # UV je (Zustand, Richtung, Ecke), OpenGL-Konvention (v = 0 unten)
    cube_uv = np.zeros((count, 6, 4, 2), dtype=np.float32)
    for s, state in enumerate(palette):
        faces = face_map.get(state, {})
        for d, direction in enumerate(DIRECTIONS):
            u0, u1, v0, v1 = tile(faces.get(direction))
            cube_uv[s, d] = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]

    lookup = _Lookup(structure)
    positions = structure.positions.astype(np.float32)
    states = structure.states
    keys = lookup.block_keys
    pos_parts: list[np.ndarray] = []
    uv_parts: list[np.ndarray] = []
    dir_parts: list[np.ndarray] = []

    # ── Vollwürfel ──
    cube_rows = np.flatnonzero(is_cube[states])
    neighbours = [lookup.neighbour_states(d, keys) for d in DIRECTIONS]
    for d in range(6):
        nb = neighbours[d][cube_rows]
        own = states[cube_rows]
        hidden = (nb >= 0) & (full_side[nb, d ^ 1] | ((nb == own) & transparent[own]))
        sel = cube_rows[~hidden]
        if sel.shape[0] == 0:
            continue
        pos_parts.append(positions[sel, None, :] + FACE_QUADS[d][None])
        uv_parts.append(cube_uv[states[sel], d])
        dir_parts.append(np.full(sel.shape[0], d, dtype=np.int8))

    # ── Modelle (alles, was kein Vollwürfel ist) ──
    dir_index = {direction: i for i, direction in enumerate(DIRECTIONS)}
    for s in np.flatnonzero(~is_cube[:count]):
        rows_s = np.flatnonzero(states == s)
        if rows_s.shape[0] == 0:
            continue
        for quad, local_uvs, cull_dir, tex in textures.block_model_quads(palette[s]):
            sel = rows_s
            if cull_dir is not None:
                d = dir_index[tuple(cull_dir)]
                nb = neighbours[d][rows_s]
                sel = rows_s[~((nb >= 0) & full_side[nb, d ^ 1])]
            if sel.shape[0] == 0:
                continue
            u0, u1, v0, v1 = tile(tex)
            uv = np.array([(u0 + lu * (u1 - u0), v0 + lv * (v1 - v0)) for lu, lv in local_uvs], dtype=np.float32)
            pos_parts.append(positions[sel, None, :] + np.asarray(quad, dtype=np.float32)[None])
            uv_parts.append(np.broadcast_to(uv, (sel.shape[0], 4, 2)))
            dir_parts.append(np.full(sel.shape[0], dir_index.get(tuple(cull_dir), -1) if cull_dir else -1, dtype=np.int8))

    if not pos_parts:
        raise ValueError("Das Bauwerk hat keine sichtbaren Flächen.")
    quads = np.concatenate(pos_parts)
    n = quads.shape[0]
    base = (np.arange(n, dtype=np.uint32) * 4)[:, None]
    indices = (base + np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)[None]).reshape(-1)
    return Mesh(
        positions=quads.reshape(-1, 3),
        uvs=np.concatenate(uv_parts).reshape(-1, 2).astype(np.float32),
        indices=indices,
        face_dirs=np.concatenate(dir_parts),
        atlas=atlas,
        grid=(cols, rows),
        alpha_mask=bool(transparent[np.unique(states)].any()),
        size=structure.size,
    )


# ── GLB ────────────────────────────────────────────────────────────────────

def _pad4(data: bytes, fill: bytes = b"\x00") -> bytes:
    return data + fill * ((4 - len(data) % 4) % 4)


def to_glb(mesh: Mesh, name: str = "Bauwerk") -> bytes:
    """GLB in bis zu drei Teilen (siehe greedy): zusammengefasste deckende Würfelseiten (einseitig, Textur
    wiederholt sich über `_TILE`), übrige deckende Flächen, durchsichtige Flächen (Alpha-Test)."""
    from app.minecraft import greedy

    width, height, length = mesh.size
    quantized = max(width, height, length) <= MAX_QUANT_EXTENT
    chunks: list[bytes] = []
    views: list[dict] = []
    accessors: list[dict] = []
    offset = 0

    def add_view(data: bytes, target: int | None = None, stride: int | None = None) -> int:
        nonlocal offset
        view = {"buffer": 0, "byteOffset": offset, "byteLength": len(data)}
        if target:
            view["target"] = target
        if stride:
            view["byteStride"] = stride
        views.append(view)
        padded = _pad4(data)
        chunks.append(padded)
        offset += len(padded)
        return len(views) - 1

    def add(data: bytes, component: int, count: int, kind: str, *, target: int | None = 34962,
            stride: int | None = None, normalized: bool = False, **extra) -> int:
        accessor = {"bufferView": add_view(data, target, stride), "componentType": component, "count": count,
                    "type": kind, **extra}
        if normalized:
            accessor["normalized"] = True
        accessors.append(accessor)
        return len(accessors) - 1

    png = io.BytesIO()
    mesh.atlas.save(png, format="PNG", optimize=True)
    image_view = add_view(png.getvalue())

    primitives, materials = [], []
    for part in greedy.optimize(mesh):
        pos = part.positions
        if quantized:
            q = np.rint(pos * QUANT).astype(np.uint16)
            q4 = np.zeros((q.shape[0], 4), dtype=np.uint16)  # 8 Byte je Eintrag (Stride muss durch 4 teilbar sein)
            q4[:, :3] = q
            position = add(q4.tobytes(), 5123, int(q.shape[0]), "VEC3", stride=8,
                           min=[int(v) for v in q.min(axis=0)], max=[int(v) for v in q.max(axis=0)])
        else:
            position = add(pos.astype(np.float32).tobytes(), 5126, int(pos.shape[0]), "VEC3",
                           min=[float(v) for v in pos.min(axis=0)], max=[float(v) for v in pos.max(axis=0)])
        attributes = {"POSITION": position}
        if part.tiles is None:
            uv = np.rint(np.clip(part.uvs, 0, 1) * 65535).astype(np.uint16)
            attributes["TEXCOORD_0"] = add(uv.tobytes(), 5123, int(uv.shape[0]), "VEC2", normalized=True)
        else:
            attributes["TEXCOORD_0"] = add(part.uvs.astype(np.float32).tobytes(), 5126, int(part.uvs.shape[0]), "VEC2")
            tiles = np.rint(np.clip(part.tiles, 0, 1) * 65535).astype(np.uint16)
            attributes["_TILE"] = add(tiles.tobytes(), 5123, int(tiles.shape[0]), "VEC4", normalized=True)
        n = part.quad_count
        indices = ((np.arange(n, dtype=np.uint32) * 4)[:, None] + np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)).reshape(-1)
        index = add(indices.tobytes(), 5125, int(indices.shape[0]), "SCALAR", target=34963)
        material = {
            "name": part.name,
            "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0.0, "roughnessFactor": 0.92},
            "doubleSided": part.double_sided,
        }
        if part.cutout:
            material.update({"alphaMode": "MASK", "alphaCutoff": 0.5})
        materials.append(material)
        primitives.append({"attributes": attributes, "indices": index, "material": len(materials) - 1})

    # Modell mittig auf den Boden stellen (x/z mittig, y ab 0), Einheit = 1 Block
    scale = 1 / QUANT if quantized else 1.0
    translation = [-(width / 2), 0.0, -(length / 2)]
    gltf = {
        "asset": {"version": "2.0", "generator": "Clan IMG Prismarine"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": name[:120] or "Bauwerk", "mesh": 0, "translation": translation,
                   "scale": [scale, scale, scale]}],
        "meshes": [{"primitives": primitives}],
        "materials": materials,
        # NEAREST: Pixel-Look wie im Spiel, kein Verschwimmen zwischen Atlas-Kacheln
        "samplers": [{"magFilter": 9728, "minFilter": 9728, "wrapS": 33071, "wrapT": 33071}],
        "textures": [{"sampler": 0, "source": 0}],
        "images": [{"bufferView": image_view, "mimeType": "image/png"}],
        "bufferViews": views,
        "accessors": accessors,
        "buffers": [{"byteLength": offset}],
        # tiled: Teile mit `_TILE` brauchen den Viewer-Shader (Kachel + fract(UV)); ohne ihn wäre die Textur gestreckt
        "extras": {"size": [width, height, length], "blocks_per_unit": 1, "tiled": True,
                   "quads": sum(p["indices"] is not None and accessors[p["indices"]]["count"] // 6 for p in primitives)},
    }
    if quantized:
        gltf["extensionsUsed"] = ["KHR_mesh_quantization"]
        gltf["extensionsRequired"] = ["KHR_mesh_quantization"]
    json_chunk = _pad4(json.dumps(gltf, separators=(",", ":")).encode(), b" ")
    bin_chunk = b"".join(chunks)
    total = 12 + 8 + len(json_chunk) + 8 + len(bin_chunk)
    return b"".join([
        struct.pack("<4sII", b"glTF", 2, total),
        struct.pack("<I4s", len(json_chunk), b"JSON"), json_chunk,
        struct.pack("<I4s", len(bin_chunk), b"BIN\x00"), bin_chunk,
    ])
