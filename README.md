# Prismarine Schem API

Konvertiert `.litematic`-Dateien (Litematica) im Arbeitsspeicher in das WorldEdit/FAWE-kompatible Sponge-Schematic-Format v2 (`.schem`).

## Endpoint

```
POST /api/v1/convert
```

- **Auth:** `Authorization: Bearer <API_TOKEN>` (erforderlich, außer für `/health`)
- **Request:** `multipart/form-data` mit Feld `file` (die `.litematic`-Datei)
- **Response:** `application/octet-stream` mit der fertigen `.schem`-Datei als Download

## Upload per curl

```bash
curl -X POST "https://<host>/api/v1/convert" \
  -H "Authorization: Bearer $API_TOKEN" \
  -F "file=@mein_bauwerk.litematic" \
  -o mein_bauwerk.schem
```

## Upload per Python (requests)

```python
import requests

url = "https://<host>/api/v1/convert"
headers = {"Authorization": "Bearer <API_TOKEN>"}

with open("mein_bauwerk.litematic", "rb") as f:
    response = requests.post(url, headers=headers, files={"file": f})

response.raise_for_status()
with open("mein_bauwerk.schem", "wb") as out:
    out.write(response.content)
```

## Fehler

| Status | Ursache |
|--------|---------|
| 400 | Datei fehlt, ist leer oder hat nicht die Endung `.litematic` |
| 401 | Fehlender oder ungültiger Bearer-Token |
| 500 | Fehler beim Parsen/Konvertieren der Litematic-Datei (Detail im JSON-Body) |

## Vorschau & 3D: `POST /api/v1/process`

Bauwerk-Datei (`.litematic`, `.schem`, `.schematic` ab Minecraft 1.13) als Multipart-Feld `file`, Bearer-Token wie oben.
Antwort ist ein ZIP:

| Datei | Inhalt |
|---|---|
| `info.json` | Maße, Blockzahl, Materialliste (deutsche Namen), gewählte Ansicht, Modellgröße |
| `thumbnail.webp` | Vorschaubild 960×600, transparenter Hintergrund, automatisch beste von 4 Ansichten |
| `model.glb` | 3D-Modell, nur sichtbare Flächen, `KHR_mesh_quantization`, 1 Einheit = 1 Block |
| `converted.litematic` | nur bei `.schem`/`.schematic` (abschaltbar mit `?converted=false`) |

Fehler kommen als JSON mit `code`: `413 too_large`, `415 unsupported`, `422 invalid`, `503 busy`, `500 failed`.

Umgebung: `MAX_UPLOAD_BYTES` (Standard 25 MB), `PROCESS_CONCURRENCY` (1 je Worker), `MINECRAFT_VERSION` (1.21.11),
`ASSET_CACHE_DIR` (Volume, Blockmodelle/Texturen werden nur einmal geladen), `MAX_VOLUME`, `MAX_BLOCKS`.
Das Vorschaubild rendert OpenGL ohne Bildschirm über Mesa (llvmpipe) – keine Grafikkarte nötig.
