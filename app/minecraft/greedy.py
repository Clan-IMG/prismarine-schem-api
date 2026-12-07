"""Netz fürs 3D-Modell im Browser verschlanken – optisch verlustfrei.

1. Zusammenfassen („greedy meshing“): nebeneinanderliegende ganze Blockseiten mit derselben Textur, in derselben
   Ebene und Richtung, werden ein Rechteck. Die Textur wiederholt sich darauf: Eckpunkte tragen lokale
   Koordinaten (0…Breite, 0…Höhe) und die Kachel im Atlas (`_TILE`); der Shader rechnet `Kachel + fract(lokal)`.
   Eine 200 Blöcke lange Steinwand: 1 statt 200 × Höhe Flächen.
2. Aufteilen in drei Teile, damit die Grafikkarte Verdecktes früh aussortieren kann (kein `discard`):
   - deckende Rechtecke aus Würfelseiten: einseitig (Rückseiten entfallen)
   - deckende übrige Flächen (Treppen, Stufen, Zäune …): beidseitig wie bisher
   - durchsichtige Flächen (Glas, Laub, Pflanzen …): mit Alpha-Test

Ergebnis z. B. Testhaus 346 k → 68 k Flächen; Plot mit Untergrund und Dächern aus Treppen 1,55 Mio. → 0,97 Mio.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.minecraft.mesh import DIRECTIONS, FACE_QUADS, UNIT_UV, Mesh

ALPHA_CUTOFF = 102  # wie im Viewer: Alpha < 0,4 wird verworfen → Kacheln mit solchen Pixeln sind „durchsichtig“
FULL_TILE = 0.9     # UV-Breite in Kacheln (Atlas-Kacheln haben einen halben Pixel Rand)


@dataclass
class Part:
    """Ein Teil des Modells. uvs: glTF-Konvention (v = 0 oben).
    tiles = None → uvs sind Atlas-Koordinaten; sonst lokale Koordinaten + Kachel (u0, v0, du, dv) je Eckpunkt."""
    name: str
    positions: np.ndarray     # (V, 3) float32
    uvs: np.ndarray           # (V, 2) float32
    tiles: np.ndarray | None  # (V, 4) float32
    double_sided: bool
    cutout: bool

    @property
    def quad_count(self) -> int:
        return int(self.positions.shape[0] // 4)


def _opaque_cells(mesh: Mesh) -> np.ndarray:
    cols, rows = mesh.grid
    alpha = np.asarray(mesh.atlas.convert("RGBA").getchannel("A"))
    th, tw = alpha.shape[0] // rows, alpha.shape[1] // cols
    cells = alpha[: th * rows, : tw * cols].reshape(rows, th, cols, tw).min(axis=(1, 3))
    return cells >= ALPHA_CUTOFF  # [Zeile von oben, Spalte]


def _cells(mesh: Mesh, uv: np.ndarray) -> np.ndarray:
    """Atlas-Kachel je Fläche (Zeile × Spalten + Spalte), aus der UV-Mitte."""
    cols, rows = mesh.grid
    center = uv.mean(axis=1)
    col = np.clip(np.floor(center[:, 0] * cols), 0, cols - 1).astype(np.int64)
    row = np.clip(np.floor((1 - center[:, 1]) * rows), 0, rows - 1).astype(np.int64)
    return row * cols + col


def _candidates(q: np.ndarray, uv: np.ndarray, grid: tuple[int, int]) -> np.ndarray:
    """Richtung 0–5 für Flächen, die genau eine ganze, achsenparallele Blockseite mit ganzer Kachel in
    Standardausrichtung sind (Ecken wie FACE_QUADS, UV wie UNIT_UV), sonst −1."""
    cols, rows = grid
    n = q.shape[0]
    lo = q.min(axis=1)
    rel = q - lo[:, None, :]
    u0, v0, u1, v1 = uv[:, 0, 0], uv[:, 0, 1], uv[:, 2, 0], uv[:, 2, 1]
    standard = ((np.abs(uv[:, 1, 0] - u1) < 1e-6) & (np.abs(uv[:, 1, 1] - v0) < 1e-6)
                & (np.abs(uv[:, 3, 0] - u0) < 1e-6) & (np.abs(uv[:, 3, 1] - v1) < 1e-6)
                & ((u1 - u0) * cols > FULL_TILE) & ((v1 - v0) * rows > FULL_TILE))
    out = np.full(n, -1, dtype=np.int8)
    for d in range(6):
        a = d // 2
        o = [i for i in range(3) if i != a]
        ok = (standard & (out < 0)
              & (np.abs(rel[:, :, o] - FACE_QUADS[d][None][:, :, o]) < 1e-4).all(axis=(1, 2))
              & (np.abs(q[:, :, a] - q[:, :1, a]) < 1e-4).all(axis=1)
              & (np.abs(lo[:, o] - np.rint(lo[:, o])) < 1e-4).all(axis=1))
        out[ok] = d
    return out


def _merge(lo: np.ndarray, cell: np.ndarray, d: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flächen einer Richtung → Rechtecke. Erst Reihen entlang der einen Achse, dann gleich lange Reihen
    übereinander. → (Ursprung (R, 3) in 1/16, Ausdehnung (R, 2) in Blöcken je Ebenenachse, Kachel (R,))."""
    a = d // 2
    o0, o1 = [i for i in range(3) if i != a]
    p = np.rint(lo * 16).astype(np.int64)
    key = np.stack([p[:, a], cell, p[:, o1], p[:, o0]], axis=1)
    key = key[np.lexsort(key.T[::-1])]
    joined = (key[1:, :3] == key[:-1, :3]).all(axis=1) & (key[1:, 3] == key[:-1, 3] + 16)
    start = np.r_[True, ~joined]
    run = np.cumsum(start) - 1
    runs = key[start]
    length = np.bincount(run)
    k2 = np.stack([runs[:, 0], runs[:, 1], runs[:, 3], length, runs[:, 2]], axis=1)
    k2 = k2[np.lexsort(k2.T[::-1])]
    joined2 = (k2[1:, :4] == k2[:-1, :4]).all(axis=1) & (k2[1:, 4] == k2[:-1, 4] + 16)
    start2 = np.r_[True, ~joined2]
    rect = np.cumsum(start2) - 1
    first = k2[start2]
    height = np.bincount(rect)
    origin = np.zeros((first.shape[0], 3), dtype=np.int64)
    origin[:, a], origin[:, o0], origin[:, o1] = first[:, 0], first[:, 2], first[:, 4]
    extent = np.stack([first[:, 3], height], axis=1)  # Blöcke entlang o0, o1
    return origin, extent, first[:, 1]


def _rect_quads(d: int, origin: np.ndarray, extent: np.ndarray, bounds: np.ndarray):
    """Ecken, lokale UV (glTF) und Kachel je Eckpunkt für Rechtecke einer Richtung."""
    a = d // 2
    o0, o1 = [i for i in range(3) if i != a]
    template = FACE_QUADS[d]
    size = np.zeros((origin.shape[0], 3), dtype=np.float32)
    size[:, o0], size[:, o1] = extent[:, 0], extent[:, 1]
    template = template.copy()
    template[:, a] = 0  # Ebenenlage steckt schon im Ursprung
    corners = origin[:, None, :].astype(np.float32) / 16 + template[None] * size[:, None, :]
    u_axis = int(np.flatnonzero(FACE_QUADS[d][1] - FACE_QUADS[d][0])[0])
    v_axis = int(np.flatnonzero(FACE_QUADS[d][3] - FACE_QUADS[d][0])[0])
    span = np.stack([size[:, u_axis], size[:, v_axis]], axis=1)
    local = UNIT_UV[None] * span[:, None, :]                                # OpenGL: v nach oben
    local = np.stack([local[..., 0], -local[..., 1]], axis=-1)              # glTF: fract(−v) = 1 − fract(v)
    u0, u1, v0, v1 = bounds[:, 0], bounds[:, 1], bounds[:, 2], bounds[:, 3]
    tile = np.stack([u0, 1 - v1, u1 - u0, v1 - v0], axis=1).astype(np.float32)
    # einseitig gezeichnet → Ecken gegen den Uhrzeigersinn von außen (FACE_QUADS oben/unten sind andersherum)
    normal = np.cross(FACE_QUADS[d][1] - FACE_QUADS[d][0], FACE_QUADS[d][2] - FACE_QUADS[d][0])
    if float(np.dot(normal, DIRECTIONS[d])) < 0:
        order = [0, 3, 2, 1]
        corners, local = corners[:, order], local[:, order]
    return corners, local, np.broadcast_to(tile[:, None, :], (tile.shape[0], 4, 4))


def optimize(mesh: Mesh) -> list[Part]:
    q = mesh.positions.reshape(-1, 4, 3)
    uv = mesh.uvs.reshape(-1, 4, 2)
    cell = _cells(mesh, uv)
    opaque = _opaque_cells(mesh).reshape(-1)[cell]
    direction = _candidates(q, uv, mesh.grid)
    lo = q.min(axis=1)

    tiled: dict[bool, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {True: [], False: []}
    for d in range(6):
        for is_opaque in (True, False):
            sel = (direction == d) & (opaque == is_opaque)
            if not sel.any():
                continue
            origin, extent, rect_cell = _merge(lo[sel], cell[sel], d)
            # Kachelgrenzen (mit Rand) aus einer beliebigen Fläche derselben Kachel
            cells, first = np.unique(cell[sel], return_index=True)
            corner = uv[sel][first]
            per_cell = np.stack([corner[:, 0, 0], corner[:, 2, 0], corner[:, 0, 1], corner[:, 2, 1]], axis=1)
            bounds = per_cell[np.searchsorted(cells, rect_cell)].astype(np.float32)
            tiled[is_opaque].append(_rect_quads(d, origin, extent, bounds))

    plain = direction < 0

    def flip(v: np.ndarray) -> np.ndarray:
        return np.stack([v[..., 0], 1 - v[..., 1]], axis=-1)

    parts: list[Part] = []
    if tiled[True]:
        pos = np.concatenate([t[0] for t in tiled[True]])
        parts.append(Part("blocks", pos.reshape(-1, 3), np.concatenate([t[1] for t in tiled[True]]).reshape(-1, 2),
                          np.concatenate([t[2] for t in tiled[True]]).reshape(-1, 4), double_sided=False, cutout=False))
    models = plain & opaque
    if models.any():
        parts.append(Part("models", q[models].reshape(-1, 3), flip(uv[models]).reshape(-1, 2), None,
                          double_sided=True, cutout=False))
    see_through = plain & ~opaque
    if tiled[False] or see_through.any():
        pos = [t[0] for t in tiled[False]] + [q[see_through]]
        uvs = [t[1] for t in tiled[False]] + [flip(uv[see_through])]
        tiles = [t[2] for t in tiled[False]] + [np.zeros((int(see_through.sum()), 4, 4), dtype=np.float32)]
        parts.append(Part("cutout", np.concatenate(pos).reshape(-1, 3), np.concatenate(uvs).reshape(-1, 2),
                          np.concatenate(tiles).reshape(-1, 4), double_sided=True, cutout=True))
    return [p for p in parts if p.quad_count]
