"""Bauwerk-Pipeline: Einlesen, Umwandeln, Mesh, GLB, Vorschaubild, Endpunkt.

Braucht Netz oder einen gefüllten ASSET_CACHE_DIR (Blockmodelle/Texturen). Das Vorschaubild braucht
OpenGL über EGL (Mesa) – ohne wird der Endpunkt-Test übersprungen.
"""
from __future__ import annotations

import gzip
import io
import json
import os
import struct
import zipfile

import numpy as np
import pytest

os.environ.setdefault("API_TOKEN", "test")

from app.minecraft import litematic_writer, mesh, structure  # noqa: E402


def _varints(values) -> bytes:
    out = bytearray()
    for v in values:
        while True:
            b = v & 0x7F
            v >>= 7
            out.append(b | (0x80 if v else 0))
            if not v:
                break
    return bytes(out)


def sponge(width: int, height: int, length: int, blocks: dict[tuple[int, int, int], str], version: int = 2) -> bytes:
    from nbtlib import ByteArray, Compound, File, Int, Short

    palette = {"minecraft:air": 0}
    for state in blocks.values():
        palette.setdefault(state, len(palette))
    data = []
    for y in range(height):
        for z in range(length):
            for x in range(width):
                data.append(palette[blocks.get((x, y, z), "minecraft:air")])
    raw = _varints(data)
    body = {
        "Version": Int(version), "DataVersion": Int(3953),
        "Width": Short(width), "Height": Short(height), "Length": Short(length),
    }
    pal = Compound({k: Int(v) for k, v in palette.items()})
    arr = ByteArray([b - 256 if b > 127 else b for b in raw])
    if version >= 3:
        body["Blocks"] = Compound({"Palette": pal, "Data": arr})
        root = Compound({"Schematic": Compound(body)})
    else:
        body.update({"Palette": pal, "BlockData": arr})
        root = Compound(body)
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb") as gz:
        File(root, root_name="Schematic" if version < 3 else "").write(gz)
    return buf.getvalue()


HOUSE = {
    **{(x, 0, z): "minecraft:stone_bricks" for x in range(4) for z in range(3)},
    **{(x, 1, z): "minecraft:oak_planks" for x in (0, 3) for z in range(3)},
    (1, 1, 0): "minecraft:glass",
    (2, 1, 1): "minecraft:oak_stairs[facing=east,half=bottom,shape=straight,waterlogged=false]",
}


def _cells(s: structure.Structure) -> set:
    return {(tuple(p), s.palette[i]) for p, i in zip(s.positions.tolist(), s.states.tolist())}


@pytest.mark.parametrize("version", [2, 3])
def test_sponge_load(version):
    s = structure.load(sponge(4, 2, 3, HOUSE, version), "haus.schem")
    assert s.size == (4, 2, 3)
    assert s.block_count == len(HOUSE)
    assert s.source_format == f"sponge{version}"


def test_schem_to_litematic_roundtrip():
    s = structure.load(sponge(4, 2, 3, HOUSE), "haus.schem")
    back = structure.load(litematic_writer.to_litematic(s, "Haus"), "haus.litematic")
    assert back.size == s.size and _cells(back) == _cells(s)


def test_legacy_schematic_unsupported():
    from nbtlib import ByteArray, Compound, File, Short, String

    root = Compound({"Width": Short(1), "Height": Short(1), "Length": Short(1),
                     "Materials": String("Alpha"), "Blocks": ByteArray([1]), "Data": ByteArray([0])})
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb") as gz:
        File(root, root_name="Schematic").write(gz)
    with pytest.raises(structure.UnsupportedFormat):
        structure.load(buf.getvalue(), "alt.schematic")


def _cube(n: int, hollow_core: str = "minecraft:stone") -> dict:
    return {(x, y, z): "minecraft:stone" for x in range(n) for y in range(n) for z in range(n)}


@pytest.mark.parametrize("fmt", ["schem", "litematic"])
def test_huge_build_falls_back_to_visible_shell(monkeypatch, fmt):
    """Mehr Blöcke als MAX_BLOCKS: nur die sichtbare Hülle kommt in die Ansicht, die Materialliste zählt alle."""
    from app.minecraft import info

    cube = structure.load(sponge(6, 6, 6, _cube(6)), "w.schem")
    data = sponge(6, 6, 6, _cube(6)) if fmt == "schem" else litematic_writer.to_litematic(cube, "w")
    monkeypatch.setattr(structure, "MAX_BLOCKS", 150)  # Würfel: 216 Blöcke, Hülle: 216 − 64 = 152 → zu viel
    with pytest.raises(structure.TooLarge):
        structure.load(data, f"w.{fmt}")
    monkeypatch.setattr(structure, "MAX_BLOCKS", 160)
    s = structure.load(data, f"w.{fmt}")
    assert s.block_count == 216 - 4 * 4 * 4
    assert sum(s.meta["hidden_blocks"].values()) == 64
    assert info.describe(s)["blocks"] == 216
    assert info.describe(s)["materials"][0]["count"] == 216


def test_volume_limit(monkeypatch):
    monkeypatch.setattr(structure, "MAX_VOLUME", 10)
    with pytest.raises(structure.TooLarge):
        structure.load(sponge(4, 2, 3, HOUSE), "haus.schem")


def test_mesh_culls_hidden_faces_and_writes_glb():
    two = {(0, 0, 0): "minecraft:stone", (1, 0, 0): "minecraft:stone"}
    m = mesh.build_mesh(structure.load(sponge(2, 1, 1, two), "zwei.schem"))
    assert m.quad_count == 10  # 2 × 6 Seiten minus die beiden aneinander liegenden
    glb = mesh.to_glb(m)
    magic, version, length = struct.unpack("<4sII", glb[:12])
    assert magic == b"glTF" and version == 2 and length == len(glb)
    json_len = struct.unpack("<I", glb[12:16])[0]
    doc = json.loads(glb[20:20 + json_len])
    assert doc["extensionsRequired"] == ["KHR_mesh_quantization"]
    # zusammengefasst: Ober-/Unterseite und beide Längsseiten je 1 Rechteck statt 2 → 6 statt 10 Flächen
    assert doc["extras"]["quads"] == 6
    prim = doc["meshes"][0]["primitives"]
    assert len(prim) == 1 and "_TILE" in prim[0]["attributes"]
    assert doc["materials"][0]["doubleSided"] is False


def test_glass_next_to_glass_is_culled():
    glass = {(0, 0, 0): "minecraft:glass", (1, 0, 0): "minecraft:glass"}
    stone_glass = {(0, 0, 0): "minecraft:stone", (1, 0, 0): "minecraft:glass"}
    assert mesh.build_mesh(structure.load(sponge(2, 1, 1, glass), "g.schem")).quad_count == 10
    # Stein hinter Glas bleibt sichtbar
    assert mesh.build_mesh(structure.load(sponge(2, 1, 1, stone_glass), "g.schem")).quad_count == 11


def _has_gl() -> bool:
    try:
        from app.minecraft import render

        render._context().release()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _has_gl(), reason="kein OpenGL (EGL) verfügbar")
def test_process_endpoint():
    from fastapi.testclient import TestClient

    from api import app

    client = TestClient(app)
    auth = {"Authorization": "Bearer test"}
    files = {"file": ("haus.schem", sponge(4, 2, 3, HOUSE), "application/octet-stream")}
    assert client.post("/api/v1/process", files=files).status_code == 401

    res = client.post("/api/v1/process", files=files, headers=auth)
    assert res.status_code == 200, res.text
    zf = zipfile.ZipFile(io.BytesIO(res.content))
    details = json.loads(zf.read("info.json"))
    views = {v["file"] for v in details["views"]}
    assert set(zf.namelist()) == {"info.json", "thumbnail.webp", "model.glb", "converted.litematic"} | views
    # Haus 2 Blöcke hoch → keine Schnitte, aber alle vier Seiten
    assert [v["kind"] for v in details["views"]] == ["aussen"] * 4
    assert all(zf.read(f)[8:12] == b"WEBP" for f in views)
    assert details["size"] == {"x": 4, "y": 2, "z": 3} and details["blocks"] == len(HOUSE)
    assert details["materials"][0] == {"id": "minecraft:stone_bricks", "name": "Steinziegel", "count": 12, "stack": 64}
    assert zf.read("thumbnail.webp")[8:12] == b"WEBP"
    from PIL import Image

    thumb = Image.open(io.BytesIO(zf.read("thumbnail.webp")))
    assert thumb.size == (960, 600) and np.asarray(thumb)[..., 3].max() == 255

    bad = client.post("/api/v1/process", files={"file": ("x.txt", b"hallo", "text/plain")}, headers=auth)
    assert bad.status_code == 415 and bad.json()["code"] == "unsupported"
    broken = client.post("/api/v1/process", files={"file": ("x.schem", b"\x1f\x8bkaputt", "x")}, headers=auth)
    assert broken.status_code == 422 and broken.json()["code"] == "invalid"


def test_materials_count_items_not_blocks():
    from app.minecraft.info import items_for_state, stack_size
    assert items_for_state("minecraft:oak_door[facing=east,half=upper]") == []
    assert items_for_state("minecraft:oak_door[facing=east,half=lower]") == [("minecraft:oak_door", 1)]
    assert items_for_state("minecraft:red_bed[facing=east,part=head]") == []
    assert items_for_state("minecraft:stone_slab[type=double]") == [("minecraft:stone_slab", 2)]
    assert items_for_state("minecraft:wall_torch[facing=east]") == [("minecraft:torch", 1)]
    assert items_for_state("minecraft:soul_wall_torch[facing=east]") == [("minecraft:soul_torch", 1)]
    assert items_for_state("minecraft:spruce_wall_hanging_sign[facing=east]") == [("minecraft:spruce_hanging_sign", 1)]
    assert items_for_state("minecraft:tube_coral_wall_fan[facing=east]") == [("minecraft:tube_coral_fan", 1)]
    assert items_for_state("minecraft:potted_poppy") == [("minecraft:flower_pot", 1), ("minecraft:poppy", 1)]
    assert items_for_state("minecraft:candle[candles=3,lit=false]") == [("minecraft:candle", 3)]
    assert items_for_state("minecraft:water[level=0]") == []
    assert items_for_state("minecraft:cobblestone_wall[up=true]") == [("minecraft:cobblestone_wall", 1)]
    assert items_for_state("minecraft:oak_stairs[half=top]") == [("minecraft:oak_stairs", 1)]
    assert [stack_size(f"minecraft:{i}") for i in ("stone", "oak_sign", "white_bed", "egg", "turtle_egg", "white_banner")] == [64, 16, 1, 16, 64, 16]
