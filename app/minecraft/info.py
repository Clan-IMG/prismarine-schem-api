"""Kennzahlen eines Bauwerks: Maße, Blockzahl, Materialliste mit deutschen Namen aus den Spieldateien.

Die Materialliste zählt Items (was man sammeln/farmen muss), nicht Blöcke:
- Tür, Bett, hohe Blumen: zwei Blöcke = ein Item · doppelte Stufe = zwei Stufen
- Wandfackel → Fackel, Wandschild → Schild, Blumentopf mit Pflanze → Topf + Pflanze, Weizen → Weizenkörner …
- Kerzen, Seegurken, Schneeschichten … zählen mit ihrer Anzahl
- Wasser, Lava, Feuer, Portale, Kolbenköpfe sind kein Material
Dazu die Stapelgröße je Item (64, 16 oder 1) für die Kisten-Rechnung im Dashboard.
"""
from __future__ import annotations

import re
from collections import Counter

import numpy as np

from app.minecraft import textures
from app.minecraft.structure import Structure

MAX_MATERIALS = 200

# nicht als Item erhältlich bzw. kein Baumaterial
NO_ITEM = {
    "water", "lava", "bubble_column", "fire", "soul_fire", "piston_head", "moving_piston", "nether_portal",
    "end_portal", "end_gateway", "frosted_ice", "air", "cave_air", "void_air",
}

# Block → Item, wo der Name abweicht
BLOCK_TO_ITEM = {
    "redstone_wire": "redstone", "tripwire": "string",
    "wheat": "wheat_seeds", "carrots": "carrot", "potatoes": "potato", "beetroots": "beetroot_seeds",
    "cocoa": "cocoa_beans", "sweet_berry_bush": "sweet_berries", "torchflower_crop": "torchflower_seeds",
    "pitcher_crop": "pitcher_pod", "melon_stem": "melon_seeds", "attached_melon_stem": "melon_seeds",
    "pumpkin_stem": "pumpkin_seeds", "attached_pumpkin_stem": "pumpkin_seeds", "bamboo_sapling": "bamboo",
    "kelp_plant": "kelp", "cave_vines": "glow_berries", "cave_vines_plant": "glow_berries",
    "weeping_vines_plant": "weeping_vines", "twisting_vines_plant": "twisting_vines",
    "big_dripleaf_stem": "big_dripleaf", "tall_seagrass": "seagrass",
    "potted_azalea_bush": "azalea", "potted_flowering_azalea_bush": "flowering_azalea",
}

# Anzahl steckt in einer Eigenschaft (eine Kerze, drei Kerzen …)
COUNT_PROPERTY = ("candles", "pickles", "eggs", "layers", "flower_amount", "segment_amount")
# mehrseitige Blöcke: ein Item je belegter Seite
MULTIFACE = {"glow_lichen", "sculk_vein", "resin_clump"}
FACES = ("north", "south", "east", "west", "up", "down")

WALL_VARIANT = re.compile(r"^(.*?)_?wall_(torch|sign|hanging_sign|banner|head|skull|fan)$")

STACK_1 = re.compile(r"(_bed$|^cake|shulker_box|^bucket_|_bucket$|^saddle$|^totem_of_undying$)")
STACK_16 = re.compile(r"(_sign$|_hanging_sign$|_banner$|^snowball$|^(blue_|brown_)?egg$|^ender_pearl$|^bucket$|^honey_bottle$|^armor_stand$)")


def stack_size(item: str) -> int:
    path = item.partition(":")[2] or item
    if path.endswith("_spawn_egg"):
        return 64
    if STACK_1.search(path):
        return 1
    if STACK_16.search(path):
        return 16
    return 64


def _props(state: str) -> dict[str, str]:
    if "[" not in state:
        return {}
    inner = state.split("[", 1)[1].rstrip("]")
    return dict(part.split("=", 1) for part in inner.split(",") if "=" in part)


def items_for_state(state: str) -> list[tuple[str, int]]:
    """Ein Blockzustand → [(Item-ID, Anzahl)] (meist genau ein Eintrag, leer = kein Material)."""
    block = state.split("[", 1)[0]
    namespace, _, path = block.partition(":")
    props = _props(state)
    if path in NO_ITEM:
        return []
    # obere Hälfte (Tür, hohe Blume, hohes Seegras) und Kopfteil des Betts zählen nicht extra
    if props.get("half") == "upper" or props.get("part") == "head":
        return []
    count = 1
    if props.get("type") == "double" and path.endswith("_slab"):
        count = 2
    for key in COUNT_PROPERTY:
        if key in props and props[key].isdigit():
            count = int(props[key])
            break
    if path in MULTIFACE:
        count = max(1, sum(props.get(face) == "true" for face in FACES))

    if path in BLOCK_TO_ITEM:
        return [(f"{namespace}:{BLOCK_TO_ITEM[path]}", count)]
    if path.startswith("potted_"):
        return [(f"{namespace}:flower_pot", 1), (f"{namespace}:{path[len('potted_'):]}", 1)]
    if path.endswith("candle_cake"):
        candle = path[: -len("_cake")]
        return [(f"{namespace}:cake", 1), (f"{namespace}:{candle}", 1)]
    wall = WALL_VARIANT.match(path)
    if wall:
        prefix, kind = wall.groups()
        return [(f"{namespace}:{prefix + '_' if prefix else ''}{kind}", count)]
    return [(block, count)]


def _german_names() -> dict:
    return textures._fetch_json("lang", "de_de") or {}


def _label(item: str, names: dict) -> str:
    namespace, _, path = item.partition(":")
    for key in (f"block.{namespace}.{path}", f"item.{namespace}.{path}"):
        if key in names:
            return str(names[key])
    return path.replace("_", " ").capitalize()


def describe(structure: Structure) -> dict:
    width, height, length = structure.size
    per_state = np.bincount(structure.states, minlength=len(structure.palette))
    totals: Counter[str] = Counter()
    for state, blocks in zip(structure.palette, per_state.tolist()):
        if blocks:
            for item, n in items_for_state(state):
                totals[item] += n * blocks
    hidden = structure.meta.get("hidden_blocks") or {}
    for state, blocks in hidden.items():  # innen liegende Blöcke sehr großer Bauwerke (nicht in der Ansicht)
        for item, n in items_for_state(state):
            totals[item] += n * blocks
    ordered = sorted(totals.items(), key=lambda kv: (-kv[1], kv[0]))
    names = _german_names()
    materials = [
        {"id": item, "name": _label(item, names), "count": int(count), "stack": stack_size(item)}
        for item, count in ordered[:MAX_MATERIALS] if count > 0
    ]
    return {
        "name": structure.name,
        "author": structure.author,
        "sourceFormat": structure.source_format,
        "dataVersion": structure.data_version,
        "size": {"x": width, "y": height, "z": length},
        "blocks": structure.block_count + sum(hidden.values()),
        "materialCount": len(totals),
        "materials": materials,
    }
