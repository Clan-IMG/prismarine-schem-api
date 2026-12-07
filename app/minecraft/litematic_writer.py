"""`Structure` → .litematic (Litematica-Format, ein Bereich).

Format wie Litematica selbst schreibt: Palette mit Luft an Index 0, Indizes lückenlos bitgepackt über
Long-Grenzen hinweg, Reihenfolge index = (y * Länge + z) * Breite + x. Version 6 lesen alle aktuellen
Litematica-Versionen; den Datenstand des Spiels trägt `MinecraftDataVersion`.
"""
from __future__ import annotations

import gzip
import io
import math
import time

import numpy as np

from app.minecraft.structure import CHUNK, Structure

LITEMATIC_VERSION = 6
LITEMATIC_SUBVERSION = 1
FALLBACK_DATA_VERSION = 3700  # 1.20.4, falls die Quelle keinen Datenstand mitbringt


def _pack(cells: np.ndarray, values: np.ndarray, volume: int, bits: int) -> np.ndarray:
    """Litematica-Bitpacking nur für belegte Zellen (Luft = 0 → keine Bits zu setzen).
    Kein Voll-Array in Volumengröße: ein großer Plot ist überwiegend Luft."""
    words = np.zeros(math.ceil(volume * bits / 64) + 1, dtype=np.uint64)
    b = np.uint64(bits)
    for start in range(0, cells.shape[0], CHUNK):
        v = values[start:start + CHUNK].astype(np.uint64)
        offset = cells[start:start + CHUNK].astype(np.uint64) * b
        word = (offset >> np.uint64(6)).astype(np.int64)
        shift = offset & np.uint64(63)
        np.bitwise_or.at(words, word, v << shift)
        crosses = (shift + b) > np.uint64(64)
        if crosses.any():
            np.bitwise_or.at(words, word[crosses] + 1, v[crosses] >> (np.uint64(64) - shift[crosses]))
    return words[:-1].view(np.int64)


def _block_state(state: str):
    from nbtlib import Compound, String

    name, _, rest = state.partition("[")
    entry = Compound({"Name": String(name)})
    if rest:
        props = Compound()
        for pair in rest.rstrip("]").split(","):
            key, _, value = pair.partition("=")
            if key:
                props[key] = String(value)
        if props:
            entry["Properties"] = props
    return entry


def to_litematic(structure: Structure, name: str = "", author: str = "Clan IMG") -> bytes:
    from nbtlib import Compound, File, Int, List, Long, LongArray, String

    width, height, length = structure.size
    volume = width * height * length
    palette = ["minecraft:air", *structure.palette]
    x, y, z = structure.positions[:, 0], structure.positions[:, 1], structure.positions[:, 2]
    cells = (y.astype(np.int64) * length + z) * width + x
    bits = max(2, math.ceil(math.log2(len(palette))))

    now = Long(int(time.time() * 1000))
    region = Compound({
        "Position": Compound({"x": Int(0), "y": Int(0), "z": Int(0)}),
        "Size": Compound({"x": Int(width), "y": Int(height), "z": Int(length)}),
        "BlockStatePalette": List[Compound]([_block_state(s) for s in palette]),
        "BlockStates": LongArray(_pack(cells, structure.states + 1, volume, bits)),
        "TileEntities": List[Compound]([]),
        "Entities": List[Compound]([]),
        "PendingBlockTicks": List[Compound]([]),
        "PendingFluidTicks": List[Compound]([]),
    })
    title = name or structure.name or "Bauwerk"
    root = Compound({
        "MinecraftDataVersion": Int(structure.data_version or FALLBACK_DATA_VERSION),
        "Version": Int(LITEMATIC_VERSION),
        "SubVersion": Int(LITEMATIC_SUBVERSION),
        "Metadata": Compound({
            "Name": String(title),
            "Author": String(structure.author or author),
            "Description": String("Umgewandelt von Clan IMG (Prismarine)"),
            "RegionCount": Int(1),
            "TotalVolume": Int(volume),
            "TotalBlocks": Int(structure.block_count),
            "TimeCreated": now,
            "TimeModified": now,
            "EnclosingSize": Compound({"x": Int(width), "y": Int(height), "z": Int(length)}),
        }),
        "Regions": Compound({title: region}),
    })
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", compresslevel=6) as gz:
        File(root, root_name="").write(gz)
    return buffer.getvalue()
