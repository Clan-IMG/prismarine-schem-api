"""Vorschaubild eines Bauwerks: echtes 3D-Rendering ohne Bildschirm (OpenGL über EGL, Mesa llvmpipe).

- Perspektive leicht von oben, vier Blickrichtungen (je 45° über Eck). Die „beste“ Ansicht gewinnt:
  viel Fläche im Bild und viel Detail (Kanten im Bild) – meist die Front mit Türen und Fenstern.
- Bildausschnitt passt sich an: erst grob rendern, dann den Sichtkegel exakt auf das Bauwerk zuschneiden
  (asymmetrischer Frustum) – kleine Bauten rücken nah heran, große passen ganz hinein.
- Blockschattierung wie im Spiel (oben hell, Seiten abgestuft), 4× MSAA und 2× Überabtastung,
  weicher Schatten darunter, transparenter Hintergrund, WebP.

Zusätzliche Ansichten (`render_views`, z. B. für den Assistenten): alle vier Seiten und Schnitte von oben –
alles oberhalb einer Stockwerkshöhe wird weggelassen, so sieht man die Räume innen.
"""
from __future__ import annotations

import io
import math
import os
import threading

import numpy as np
from PIL import Image, ImageFilter

from app.minecraft.mesh import Mesh

THUMB_W = int(os.getenv("THUMB_WIDTH", "960"))
THUMB_H = int(os.getenv("THUMB_HEIGHT", "600"))   # 16:10
SUPERSAMPLE = 3
PROBE_W, PROBE_H = 240, 150
FOV_Y = math.radians(28)
PITCH = math.radians(30)
YAWS = (45.0, 135.0, 225.0, 315.0)
MARGIN = 0.06   # Rand um das Bauwerk (Anteil der Bildbreite)
VIEW_W = int(os.getenv("VIEW_WIDTH", "768"))
VIEW_H = int(os.getenv("VIEW_HEIGHT", "480"))
VIEW_SUPERSAMPLE = 2
CUT_PITCH = math.radians(58)   # Schnitte steiler von oben – man schaut in die Räume
MAX_CUTS = 3
VIEW_BACKGROUND = (226, 230, 235, 255)  # neutral hell: Bildmodelle lesen Transparenz unterschiedlich
_LOCK = threading.Lock()  # llvmpipe nutzt ohnehin alle Kerne – Renderings nacheinander

VERTEX = """
#version 330
uniform mat4 mvp;
in vec3 in_pos;
in vec2 in_uv;
out vec2 v_uv;
out vec3 v_pos;
void main() {
    v_uv = in_uv;
    v_pos = in_pos;
    gl_Position = mvp * vec4(in_pos, 1.0);
}
"""
FRAGMENT = """
#version 330
uniform sampler2DArray tiles;
uniform vec2 grid;
uniform bool alpha_mask;
uniform float cut_y;
in vec2 v_uv;
in vec3 v_pos;
out vec4 color;
void main() {
    // Atlas-UV → Kachel + Position in der Kachel; jede Kachel hat eigene Mipmaps (kein Moiré, kein Überlaufen)
    if (v_pos.y > cut_y) discard;  // Schnittansicht: alles darüber weglassen
    vec2 g = v_uv * grid;
    vec2 cell = floor(g);
    float layer = (grid.y - 1.0 - cell.y) * grid.x + cell.x;
    vec4 tex = textureGrad(tiles, vec3(g - cell, layer), dFdx(g), dFdy(g));
    if (alpha_mask && tex.a < 0.35) discard;
    // Flächennormale aus den Ableitungen – Schattierung wie Minecraft je Achse
    vec3 n = normalize(cross(dFdx(v_pos), dFdy(v_pos)));
    vec3 a = abs(n);
    float shade = a.y > 0.5 ? (n.y > 0.0 ? 1.0 : 0.5) : (a.z > a.x ? 0.82 : 0.64);
    color = vec4(tex.rgb * shade, 1.0);
}
"""


def _context():
    import moderngl

    errors = []
    # Gerät 0 ist auf Servern mit Grafikkarte die GPU (ohne Rechte), sonst direkt das Software-Gerät
    for index in range(4):
        try:
            return moderngl.create_standalone_context(backend="egl", device_index=index)
        except Exception as exc:  # nächstes Gerät probieren
            errors.append(str(exc))
            if "found" in str(exc) and "devices" in str(exc):
                break
    raise RuntimeError("Kein OpenGL-Gerät verfügbar: " + "; ".join(errors))


def _perspective(aspect: float, near: float, far: float) -> np.ndarray:
    f = 1 / math.tan(FOV_Y / 2)
    return np.array([
        [f / aspect, 0, 0, 0],
        [0, f, 0, 0],
        [0, 0, (far + near) / (near - far), 2 * far * near / (near - far)],
        [0, 0, -1, 0],
    ], dtype=np.float64)


def _look_at(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    fwd = target - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    m = np.identity(4)
    m[0, :3], m[1, :3], m[2, :3] = right, up, -fwd
    m[:3, 3] = -m[:3, :3] @ eye
    return m


class _Scene:
    def __init__(self, ctx, mesh: Mesh):
        self.ctx = ctx
        self.mesh = mesh
        self.prog = ctx.program(vertex_shader=VERTEX, fragment_shader=FRAGMENT)
        vbo = ctx.buffer(np.hstack([mesh.positions, mesh.uvs]).astype("f4").tobytes())
        ibo = ctx.buffer(mesh.indices.astype("u4").tobytes())
        self.vao = ctx.vertex_array(self.prog, [(vbo, "3f 2f", "in_pos", "in_uv")], index_buffer=ibo, index_element_size=4)
        import moderngl

        cols, rows = mesh.grid
        atlas = mesh.atlas.convert("RGBA")
        tile_w, tile_h = atlas.width // cols, atlas.height // rows
        layers = b"".join(
            atlas.crop((c * tile_w, r * tile_h, (c + 1) * tile_w, (r + 1) * tile_h)).transpose(Image.FLIP_TOP_BOTTOM).tobytes()
            for r in range(rows) for c in range(cols)
        )
        self.texture = ctx.texture_array((tile_w, tile_h, cols * rows), 4, layers)
        self.texture.build_mipmaps()
        self.texture.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.NEAREST)  # nah: Pixel-Look, fern: gefiltert
        self.texture.anisotropy = 8.0
        self.prog["grid"].value = (float(cols), float(rows))
        self.prog["alpha_mask"].value = mesh.alpha_mask
        self.prog["cut_y"].value = 1e9
        w, h, l = mesh.size
        self.center = np.array([w / 2, h / 2, l / 2])
        self.radius = 0.5 * math.sqrt(w * w + h * h + l * l)

    def matrices(self, yaw_deg: float, aspect: float, pitch: float = PITCH) -> np.ndarray:
        yaw = math.radians(yaw_deg)
        distance = self.radius / math.sin(FOV_Y / 2) * 1.05
        direction = np.array([math.cos(pitch) * math.sin(yaw), math.sin(pitch), math.cos(pitch) * math.cos(yaw)])
        eye = self.center + direction * distance
        near = max(0.05, distance - self.radius * 1.2)
        far = distance + self.radius * 1.2
        return _perspective(aspect, near, far) @ _look_at(eye, self.center)

    def draw(self, mvp: np.ndarray, width: int, height: int, samples: int) -> np.ndarray:
        ctx = self.ctx
        fbo = ctx.framebuffer(
            color_attachments=[ctx.renderbuffer((width, height), 4, samples=samples)],
            depth_attachment=ctx.depth_renderbuffer((width, height), samples=samples),
        )
        fbo.use()
        ctx.enable(ctx.DEPTH_TEST)
        ctx.clear(0, 0, 0, 0)
        self.prog["mvp"].write(mvp.T.astype("f4").tobytes())
        self.texture.use(0)
        self.vao.render()
        if samples:
            out = ctx.framebuffer(color_attachments=[ctx.renderbuffer((width, height), 4)])
            ctx.copy_framebuffer(out, fbo)
            data = out.read(components=4)
            out.release()
        else:
            data = fbo.read(components=4)
        fbo.release()
        return np.frombuffer(data, dtype=np.uint8).reshape(height, width, 4)[::-1]


def _score(img: np.ndarray) -> float:
    """Fläche + Detailreichtum (Helligkeitskanten innerhalb des Bauwerks)."""
    alpha = img[..., 3] > 0
    coverage = alpha.mean()
    if coverage == 0:
        return 0.0
    lum = img[..., :3].astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    gx = np.abs(np.diff(lum, axis=1))[:-1, :]
    gy = np.abs(np.diff(lum, axis=0))[:, :-1]
    inside = alpha[:-1, :-1] & alpha[1:, :-1] & alpha[:-1, 1:]
    detail = float((gx + gy)[inside].mean()) if inside.any() else 0.0
    return coverage * 0.6 + (detail / 40.0) * 0.4


def _ndc_bounds(img: np.ndarray) -> tuple[float, float, float, float] | None:
    ys, xs = np.nonzero(img[..., 3] > 0)
    if xs.size == 0:
        return None
    h, w = img.shape[:2]
    x0, x1 = xs.min() / w * 2 - 1, (xs.max() + 1) / w * 2 - 1
    y1, y0 = 1 - ys.min() / h * 2, 1 - (ys.max() + 1) / h * 2
    return x0, x1, y0, y1


def _with_shadow(img: Image.Image) -> Image.Image:
    """Weicher Schatten unter dem Bauwerk – hebt es auf jedem Hintergrund ab."""
    alpha = img.getchannel("A")
    blur = max(4, img.width // 90)
    shadow = Image.new("RGBA", img.size, (0, 0, 0, 0))
    mask = alpha.point(lambda a: int(a * 0.28)).filter(ImageFilter.GaussianBlur(blur))
    shadow.putalpha(mask)
    canvas = Image.new("RGBA", img.size, (0, 0, 0, 0))
    canvas.alpha_composite(shadow, (0, max(2, img.height // 90)))
    canvas.alpha_composite(img)
    return canvas


def _framed(scene: _Scene, yaw: float, aspect: float, pitch: float = PITCH) -> np.ndarray | None:
    """Kamera so zuschneiden, dass das (sichtbare) Bauwerk das Bild füllt; None = nichts im Bild."""
    base = scene.matrices(yaw, aspect, pitch)
    rect = _ndc_bounds(scene.draw(base, PROBE_W, PROBE_H, 0))
    if rect is None:
        return None
    # Seitenverhältnis: NDC-x ist bezogen auf die Breite, NDC-y auf die Höhe
    x0, x1, y0, y1 = rect
    half_w, half_h = (x1 - x0) / 2, (y1 - y0) / 2
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = max(half_w, half_h) * (1 + MARGIN * 2)
    fit = np.identity(4)
    fit[0, 0], fit[0, 3] = 1 / half, -cx / half
    fit[1, 1], fit[1, 3] = 1 / half, -cy / half
    return fit @ base


def cut_heights(mesh: Mesh) -> list[float]:
    """Schnitthöhen für Innenansichten: knapp über den Böden der Stockwerke.

    Böden = Höhen mit vielen waagerechten Flächen. Geschnitten wird 2,5 Blöcke darüber (Wände stehen noch,
    Decke und alles darüber fehlen). Das oberste Niveau (meist Dach) zählt nicht."""
    height = mesh.size[1]
    if height < 4 or mesh.positions.shape[0] < 4:
        return []
    quads = mesh.positions.reshape(-1, 4, 3)
    ys = quads[..., 1]
    flat = np.all(np.abs(ys - ys[:, :1]) < 1e-4, axis=1) & np.all(np.abs(ys - np.round(ys)) < 1e-4, axis=1)
    levels = np.round(ys[flat, 0]).astype(np.int64)
    if levels.size == 0:
        return []
    counts = np.bincount(levels, minlength=height + 1)
    order = [int(y) for y in np.argsort(counts)[::-1] if counts[y] >= counts.max() * 0.2 and y <= height - 3]
    chosen: list[int] = []
    for y in order:
        if all(abs(y - c) >= 3 for c in chosen):
            chosen.append(y)
        if len(chosen) == MAX_CUTS:
            break
    if not chosen:
        chosen = [int(height * 0.35), int(height * 0.65)]
    return [min(c + 2.5, height - 0.5) for c in sorted(chosen)]


def _finish(raw: np.ndarray, width: int, height: int, background: tuple[int, int, int, int] | None) -> Image.Image:
    image = _with_shadow(Image.fromarray(raw, "RGBA").resize((width, height), Image.LANCZOS))
    if background is None:
        return image
    canvas = Image.new("RGBA", image.size, background)
    canvas.alpha_composite(image)
    return canvas.convert("RGB")


def render_views(mesh: Mesh, width: int = VIEW_W, height: int = VIEW_H) -> list[tuple[dict, bytes]]:
    """Alle vier Seiten + Schnitte von oben, je WebP auf neutralem Hintergrund.

    Rückgabe: [({"kind": "aussen"|"schnitt", "yaw": …, "cut": Höhe|None, "file": …}, Bytes)]"""
    plan: list[tuple[str, float, float | None, float]] = [("aussen", yaw, None, PITCH) for yaw in YAWS]
    plan += [("schnitt", 45.0, cut, CUT_PITCH) for cut in cut_heights(mesh)]
    out: list[tuple[dict, bytes]] = []
    with _LOCK:
        ctx = _context()
        try:
            scene = _Scene(ctx, mesh)
            samples = min(4, ctx.max_samples)
            aspect = width / height
            for kind, yaw, cut, pitch in plan:
                scene.prog["cut_y"].value = cut if cut is not None else 1e9
                mvp = _framed(scene, yaw, aspect, pitch)
                if mvp is None:
                    continue
                raw = scene.draw(mvp, width * VIEW_SUPERSAMPLE, height * VIEW_SUPERSAMPLE, samples)
                image = _finish(raw, width, height, VIEW_BACKGROUND)
                buf = io.BytesIO()
                image.save(buf, format="WEBP", quality=82, method=4)
                name = f"views/{kind}-{int(yaw):03d}" + (f"-y{int(cut)}" if cut is not None else "") + ".webp"
                out.append(({"kind": kind, "yaw": yaw, "cut": cut, "file": name}, buf.getvalue()))
        finally:
            ctx.release()
    return out


def render_thumbnail(mesh: Mesh, width: int = THUMB_W, height: int = THUMB_H) -> tuple[bytes, float]:
    """WebP-Bytes und gewählte Blickrichtung (Grad)."""
    with _LOCK:
        ctx = _context()
        try:
            scene = _Scene(ctx, mesh)
            aspect = width / height
            best = None
            for yaw in YAWS:
                mvp = _framed(scene, yaw, aspect)
                if mvp is None:
                    continue
                framed = scene.draw(mvp, PROBE_W, PROBE_H, 0)
                score = _score(framed)
                if best is None or score > best[0]:
                    best = (score, yaw, mvp)
            if best is None:
                raise ValueError("Das Bauwerk ist im Bild nicht sichtbar.")
            _, yaw, mvp = best
            samples = min(4, ctx.max_samples)
            big = scene.draw(mvp, width * SUPERSAMPLE, height * SUPERSAMPLE, samples)
        finally:
            ctx.release()

    image = _finish(big, width, height, None)
    out = io.BytesIO()
    image.save(out, format="WEBP", quality=88, method=4)
    return out.getvalue(), yaw
