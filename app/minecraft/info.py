"""Kennzahlen eines Bauwerks: Maße, Blockzahl, Materialliste mit deutschen Namen aus den Spieldateien."""
from __future__ import annotations

import numpy as np

from app.minecraft import textures
from app.minecraft.structure import Structure

MAX_MATERIALS = 200


def _german_names() -> dict:
    return textures._fetch_json("lang", "de_de") or {}


def _label(block: str, names: dict) -> str:
    namespace, _, path = block.partition(":")
    for key in (f"block.{namespace}.{path}", f"item.{namespace}.{path}"):
        if key in names:
            return str(names[key])
    return path.replace("_", " ").capitalize()


def describe(structure: Structure) -> dict:
    width, height, length = structure.size
    # Zustände zusammenfassen: Treppe nach Osten und nach Westen sind dasselbe Material
    blocks = [state.split("[", 1)[0] for state in structure.palette]
    unique, inverse = np.unique(np.array(blocks), return_inverse=True)
    counts = np.bincount(inverse[structure.states], minlength=unique.shape[0])
    order = np.argsort(-counts, kind="stable")
    names = _german_names()
    materials = [
        {"id": str(unique[i]), "name": _label(str(unique[i]), names), "count": int(counts[i])}
        for i in order[:MAX_MATERIALS] if counts[i] > 0
    ]
    return {
        "name": structure.name,
        "author": structure.author,
        "sourceFormat": structure.source_format,
        "dataVersion": structure.data_version,
        "size": {"x": width, "y": height, "z": length},
        "blocks": structure.block_count,
        "materialCount": int((counts > 0).sum()),
        "materials": materials,
    }
