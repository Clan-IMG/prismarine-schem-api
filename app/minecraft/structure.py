"""Bauwerk-Dateien einlesen: .litematic (Litematica) und .schem/.schematic (Sponge v1–v3).

Alles landet in einer gemeinsamen `Structure`: Positionen und Palettenindex aller festen Blöcke
(ohne Luft), auf (0, 0, 0) verschoben. Vektorisiert mit numpy – auch große Bauten in Sekunden.

Schutz vor präparierten Dateien (kleine Datei, riesiger Inhalt):
- entpackte NBT-Daten höchstens MAX_NBT_BYTES
- Volumen (Breite × Höhe × Länge) höchstens MAX_VOLUME je Datei → `TooLarge`
- feste Blöcke höchstens MAX_BLOCKS → `TooLarge`
"""
from __future__ import annotations

import gzip
import io
import math
import os
from dataclasses import dataclass, field

import numpy as np

MAX_NBT_BYTES = int(os.getenv("MAX_NBT_BYTES", str(256 * 1024 * 1024)))
# Entpacken läuft abschnittsweise (Speicher ∝ Blöcke, nicht Volumen): 512 Mio. Zellen ≈ Plot 1024×512×1024 halb
MAX_VOLUME = int(os.getenv("MAX_VOLUME", str(512_000_000)))
# Ganze Plots mit Untergrund: clan-plot (247×190×204) hat 5,1 Mio. Blöcke → 24 s, ~1,2 GB Spitze inkl. Ansichten.
# Der Untergrund kostet kaum Flächen (nur außen sichtbar); Speicher/Zeit wachsen mit den Blöcken.
MAX_BLOCKS = int(os.getenv("MAX_BLOCKS", str(8_000_000)))
AIR = frozenset({"minecraft:air", "minecraft:cave_air", "minecraft:void_air"})
CHUNK = 4_000_000  # Zellen je Durchgang beim Entpacken (begrenzt den Speicher)


class StructureError(ValueError):
    """Datei kaputt oder unbekanntes Format – Meldung ist für Menschen gedacht."""


class UnsupportedFormat(StructureError):
    pass


class TooLarge(StructureError):
    pass


@dataclass
class Structure:
    palette: list[str]                 # Blockzustände, z. B. "minecraft:oak_stairs[facing=east,half=bottom]"
    positions: np.ndarray              # (N, 3) int32 x, y, z ab 0
    states: np.ndarray                 # (N,) int32 Index in `palette`
    size: tuple[int, int, int]         # Breite (x), Höhe (y), Länge (z) der Hülle aller festen Blöcke
    data_version: int
    name: str = ""
    author: str = ""
    source_format: str = ""            # litematic | sponge1 | sponge2 | sponge3
    meta: dict = field(default_factory=dict)

    @property
    def block_count(self) -> int:
        return int(self.states.shape[0])


# ── NBT ────────────────────────────────────────────────────────────────────

def _read_nbt(data: bytes):
    from nbtlib import File as NbtFile

    if data[:2] == b"\x1f\x8b":
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(data)) as gz:
                raw = gz.read(MAX_NBT_BYTES + 1)
        except (OSError, EOFError) as exc:
            raise StructureError("Die Datei ist beschädigt (gzip).") from exc
        if len(raw) > MAX_NBT_BYTES:
            raise TooLarge("Die Datei ist entpackt zu groß.")
    else:
        raw = data
    try:
        return NbtFile.parse(io.BytesIO(raw))
    except Exception as exc:
        raise StructureError("Die Datei ist keine gültige NBT-Datei.") from exc


def _state_string(name: str, props) -> str:
    name = str(name)
    if ":" not in name:
        name = f"minecraft:{name}"
    if not props:
        return name
    joined = ",".join(f"{k}={v}" for k, v in sorted((str(k), str(v)) for k, v in props.items()))
    return f"{name}[{joined}]"


def _check_volume(width: int, height: int, length: int) -> int:
    volume = width * height * length
    if volume <= 0:
        raise StructureError("Das Bauwerk ist leer.")
    if volume > MAX_VOLUME:
        raise TooLarge(f"Das Bauwerk ist zu groß ({width}×{height}×{length}).")
    return volume


# ── Litematica ─────────────────────────────────────────────────────────────

def _iter_litematic(longs, bits: int, volume: int):
    """Litematica packt Indizes lückenlos über Long-Grenzen hinweg (nicht wie Minecraft-Chunks).
    Liefert (Start, Indizes) je Abschnitt – nie das ganze Volumen auf einmal (Plots sind meist Luft)."""
    words = np.asarray(longs, dtype=np.int64).view(np.uint64)
    words = np.append(words, np.uint64(0))
    mask = np.uint64((1 << bits) - 1)
    b = np.uint64(bits)
    for start in range(0, volume, CHUNK):
        idx = np.arange(start, min(volume, start + CHUNK), dtype=np.uint64)
        offset = idx * b
        word = (offset >> np.uint64(6)).astype(np.int64)
        shift = offset & np.uint64(63)
        low = words[word] >> shift
        # Bits aus dem nächsten Long nur, wenn der Eintrag über die Grenze reicht (Shift 64 vermeiden)
        crosses = (shift + b) > np.uint64(64)
        high = np.zeros_like(low)
        if crosses.any():
            high[crosses] = words[word[crosses] + 1] << (np.uint64(64) - shift[crosses])
        yield start, ((low | high) & mask).astype(np.int32)


def _solid_cells(chunks, air: np.ndarray, palette_size: int):
    """Abschnittsweise: Zellindizes und Paletten-Indizes aller Nicht-Luft-Blöcke."""
    cells: list[np.ndarray] = []
    states: list[np.ndarray] = []
    total = 0
    for start, values in chunks:
        values = np.where((values >= 0) & (values < palette_size), values, palette_size)  # kaputt → Luft
        solid = np.flatnonzero(~air[values])
        if solid.shape[0]:
            total += solid.shape[0]
            if total > MAX_BLOCKS:
                raise TooLarge(f"Das Bauwerk hat mehr als {MAX_BLOCKS:,} Blöcke.".replace(",", "."))
            cells.append(solid.astype(np.int64) + start)
            states.append(values[solid])
    if not cells:
        return np.zeros(0, np.int64), np.zeros(0, np.int32)
    return np.concatenate(cells), np.concatenate(states)


def _shell_cells(make_chunks, volume: int, air: np.ndarray, palette_size: int,
                 width: int, height: int, length: int):
    """Für Bauwerke mit mehr Blöcken als MAX_BLOCKS: nur die sichtbare Hülle (feste Blöcke mit mindestens einer
    Luft-/Außenseite) kommt in die Geometrie – innen liegende Blöcke sieht man nie. Die Zahl aller Blöcke bleibt
    für die Materialliste erhalten (`counts` je Palettenzustand, alle festen Blöcke).
    Speicher: ein Byte je Zelle des Volumens (höchstens MAX_VOLUME)."""
    occupied = np.zeros(volume, dtype=bool)
    counts = np.zeros(palette_size + 1, dtype=np.int64)
    for start, values in make_chunks():
        values = np.where((values >= 0) & (values < palette_size), values, palette_size)
        solid = ~air[values]
        occupied[start:start + values.shape[0]] = solid
        counts += np.bincount(values[solid], minlength=palette_size + 1)
    grid = occupied.reshape(height, length, width)
    plane = length * width
    cells: list[np.ndarray] = []
    total = 0
    empty = np.zeros((length, width), dtype=bool)
    for y in range(height):
        here = grid[y]
        if not here.any():
            continue
        below = grid[y - 1] if y > 0 else empty
        above = grid[y + 1] if y + 1 < height else empty
        inner = here & below & above
        inner[1:, :] &= here[:-1, :]
        inner[0, :] = False
        inner[:-1, :] &= here[1:, :]
        inner[-1, :] = False
        inner[:, 1:] &= here[:, :-1]
        inner[:, 0] = False
        inner[:, :-1] &= here[:, 1:]
        inner[:, -1] = False
        visible = np.flatnonzero((here & ~inner).ravel()) + y * plane
        total += visible.shape[0]
        if total > MAX_BLOCKS:
            raise TooLarge(f"Das Bauwerk hat mehr als {MAX_BLOCKS:,} sichtbare Blöcke.".replace(",", "."))
        cells.append(visible.astype(np.int64))
    del occupied, grid
    if not cells:
        return np.zeros(0, np.int64), np.zeros(0, np.int32), counts[:palette_size]
    cells_all = np.concatenate(cells)
    states = np.zeros(cells_all.shape[0], dtype=np.int32)
    for start, values in make_chunks():
        lo, hi = np.searchsorted(cells_all, [start, start + values.shape[0]])
        if hi > lo:
            local = values[cells_all[lo:hi] - start]
            states[lo:hi] = np.where((local >= 0) & (local < palette_size), local, 0)
    return cells_all, states, counts[:palette_size]


def _solid_or_shell(make_chunks, volume: int, air: np.ndarray, local: list[str],
                    width: int, height: int, length: int, hidden: dict[str, int]):
    """Alle festen Blöcke – bei mehr als MAX_BLOCKS nur die sichtbare Hülle (Rest zählt in `hidden`)."""
    try:
        return _solid_cells(make_chunks(), air, len(local))
    except TooLarge:
        solid, values, counts = _shell_cells(make_chunks, volume, air, len(local), width, height, length)
        shown = np.bincount(values, minlength=len(local))
        for name, full, seen in zip(local, counts.tolist(), shown.tolist()):
            if full > seen:
                hidden[name] = hidden.get(name, 0) + full - seen
        return solid, values


def load_litematic(data: bytes) -> Structure:
    root = _read_nbt(data)
    regions = root.get("Regions")
    if not regions:
        raise StructureError("Die Litematic-Datei enthält keine Bereiche.")

    palette_index: dict[str, int] = {}  # Zustand → gemeinsamer Index über alle Bereiche
    all_pos: list[np.ndarray] = []
    all_states: list[np.ndarray] = []
    hidden: dict[str, int] = {}  # innen liegende Blöcke, die nicht in der Geometrie stehen (nur bei sehr großen Bauwerken)
    total = 0
    for region in regions.values():
        pos, size = region["Position"], region["Size"]
        sx, sy, sz = int(size["x"]), int(size["y"]), int(size["z"])
        width, height, length = abs(sx), abs(sy), abs(sz)
        volume = _check_volume(width, height, length)
        # negative Größe: Bereich erstreckt sich von Position in die negative Richtung
        ox = int(pos["x"]) + (sx + 1 if sx < 0 else 0)
        oy = int(pos["y"]) + (sy + 1 if sy < 0 else 0)
        oz = int(pos["z"]) + (sz + 1 if sz < 0 else 0)

        local = [_state_string(e["Name"], e.get("Properties")) for e in region["BlockStatePalette"]]
        bits = max(2, math.ceil(math.log2(max(2, len(local)))))
        longs = region["BlockStates"]
        if len(longs) < math.ceil(volume * bits / 64):
            raise StructureError("Die Litematic-Datei ist unvollständig.")
        remap = np.array([palette_index.setdefault(s, len(palette_index)) for s in local], dtype=np.int32)
        air = np.array([s.split("[")[0] in AIR for s in local] + [True], dtype=bool)
        solid, values = _solid_or_shell(lambda: _iter_litematic(longs, bits, volume), volume, air, local,
                                        width, height, length, hidden)
        total += solid.shape[0]
        if total > MAX_BLOCKS:
            raise TooLarge(f"Das Bauwerk hat mehr als {MAX_BLOCKS:,} Blöcke.".replace(",", "."))
        # Litematica: index = (y * length + z) * width + x
        x = solid % width
        z = (solid // width) % length
        y = solid // (width * length)
        all_pos.append(np.stack([x + ox, y + oy, z + oz], axis=1).astype(np.int32))
        all_states.append(remap[values])

    meta = root.get("Metadata") or {}
    built = _finish(list(palette_index), all_pos, all_states, int(root.get("MinecraftDataVersion", 0)),
                    str(meta.get("Name", "")), str(meta.get("Author", "")), "litematic")
    if hidden:
        built.meta["hidden_blocks"] = hidden
    return built


# ── Sponge (.schem / neuere .schematic) ────────────────────────────────────

VARINT_CHUNK_BYTES = 8 * 1024 * 1024


def _iter_varints(raw: bytes, count: int):
    """Sponge-Blockdaten (Varints) abschnittsweise dekodieren → (Start, Werte)."""
    b = np.frombuffer(raw, dtype=np.uint8)
    pos = produced = 0
    while produced < count:
        seg = b[pos:pos + VARINT_CHUNK_BYTES]
        ends = np.flatnonzero((seg & 0x80) == 0)[: count - produced]
        if ends.shape[0] == 0:
            raise StructureError("Die Blockdaten der Schematic sind unvollständig.")
        starts = np.concatenate(([0], ends[:-1] + 1))
        lengths = ends - starts + 1
        if lengths.max(initial=1) > 5:
            raise StructureError("Die Blockdaten der Schematic sind beschädigt.")
        values = np.zeros(ends.shape[0], dtype=np.int64)
        for k in range(int(lengths.max(initial=1))):
            has = lengths > k
            values[has] |= (seg[starts[has] + k].astype(np.int64) & 0x7F) << (7 * k)
        yield produced, values.astype(np.int32)
        produced += ends.shape[0]
        pos += int(ends[-1]) + 1


def load_sponge(data: bytes) -> Structure:
    root = _read_nbt(data)
    schem = root.get("Schematic") if "Schematic" in root and hasattr(root.get("Schematic"), "keys") else root
    if "Blocks" in schem and "Materials" in schem:
        raise UnsupportedFormat("Altes Schematic-Format (vor Minecraft 1.13) wird nicht unterstützt.")
    version = int(schem.get("Version", 1))
    width, height, length = (int(schem["Width"]) & 0xFFFF, int(schem["Height"]) & 0xFFFF,
                             int(schem["Length"]) & 0xFFFF)
    volume = _check_volume(width, height, length)

    if version >= 3:
        blocks = schem.get("Blocks") or {}
        palette_nbt, raw = blocks.get("Palette"), blocks.get("Data")
    else:
        palette_nbt, raw = schem.get("Palette"), schem.get("BlockData")
    if palette_nbt is None or raw is None:
        raise StructureError("Die Schematic enthält keine Blockdaten.")

    size = max(int(v) for v in palette_nbt.values()) + 1 if len(palette_nbt) else 1
    local = ["minecraft:air"] * size
    for state, idx in palette_nbt.items():
        name, _, props = str(state).partition("[")
        local[int(idx)] = (name if ":" in name else f"minecraft:{name}") + (f"[{props}" if props else "")
    raw_bytes = np.asarray(raw, dtype=np.int8).view(np.uint8).tobytes()
    air = np.array([s.split("[")[0] in AIR for s in local] + [True], dtype=bool)
    hidden: dict[str, int] = {}
    solid, values = _solid_or_shell(lambda: _iter_varints(raw_bytes, volume), volume, air, local,
                                    width, height, length, hidden)
    # Sponge: index = (y * length + z) * width + x
    x = solid % width
    z = (solid // width) % length
    y = solid // (width * length)
    meta = schem.get("Metadata") or {}
    built = _finish(local, [np.stack([x, y, z], axis=1).astype(np.int32)], [values.astype(np.int32)],
                    int(schem.get("DataVersion", 0)), str(meta.get("Name", "")), str(meta.get("Author", "")),
                    f"sponge{version}")
    if hidden:
        built.meta["hidden_blocks"] = hidden
    return built


def _finish(palette, all_pos, all_states, data_version, name, author, fmt) -> Structure:
    positions = np.concatenate(all_pos) if all_pos else np.zeros((0, 3), np.int32)
    states = np.concatenate(all_states) if all_states else np.zeros(0, np.int32)
    if states.shape[0] == 0:
        raise StructureError("Das Bauwerk enthält keine Blöcke.")
    # Palette ohne Lücken (nur genutzte Zustände) und Bauwerk auf 0/0/0
    used, states = np.unique(states, return_inverse=True)
    palette = [palette[i] for i in used]
    positions = positions - positions.min(axis=0)
    size = tuple(int(v) + 1 for v in positions.max(axis=0))
    return Structure(palette=palette, positions=positions.astype(np.int32), states=states.astype(np.int32),
                     size=size, data_version=data_version, name=name, author=author, source_format=fmt)


# ── Einstieg ───────────────────────────────────────────────────────────────

EXTENSIONS = (".litematic", ".schem", ".schematic")


def load(data: bytes, filename: str) -> Structure:
    lower = (filename or "").lower()
    if not data:
        raise StructureError("Die Datei ist leer.")
    if lower.endswith(".litematic"):
        return load_litematic(data)
    if lower.endswith((".schem", ".schematic")):
        return load_sponge(data)
    raise UnsupportedFormat("Nur .litematic, .schem und .schematic werden unterstützt.")
