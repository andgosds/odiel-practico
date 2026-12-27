"""Acceso local a las ortofotos rectificadas y a las anotaciones del Odiel."""
import json
from pathlib import Path
from itertools import combinations
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt
from skimage.draw import line

RAIZ = Path(__file__).resolve().parents[1]
DATOS = RAIZ / "datos"
RES = RAIZ / "resultados"
SALIDA = RAIZ / "practica"
SALIDA.mkdir(exist_ok=True)


def leer(p):
    return json.loads(p.read_text(encoding="utf-8"))


GEO = leer(DATOS / "geografia.json")
ESCALA = GEO["escala"]
CASOS = leer(DATOS / "anotaciones.json")
FICHA = {c["id"]: c for c in CASOS}
GRUPOS = {"train": ("T01", "T02", "T06"), "val": ("T04", "T05"), "test": ("T07", "T08")}


def ids(parte):
    return [c["id"] for c in CASOS if c["particion"] == parte]


def tira(tramo):
    with np.load(DATOS / "tiras.npz") as z:
        return z[tramo]


@lru_cache(maxsize=7)
def geometria(tramo):
    with np.load(DATOS / "tiras.npz") as z:
        campos = {k: z[tramo+k] for k in ("x", "y", "nx", "ny", "izq", "der")}
    return dict(hoja=GEO["tramos"][tramo], **campos)


def recortar(rgb, ficha):
    y, x = int(ficha["fila"]), int(ficha["columna"])
    recorte = rgb[y:y+256, x:x+256]
    if recorte.shape != (256, 256, 3) or min(x, y) < 0:
        raise ValueError("Recorte fuera de la tira")
    return recorte.copy()


def fotos(claves):
    # Descomprimir solo una vez por tramo, respetando el orden de las fichas.
    x = np.empty((len(claves), 256, 256, 3), dtype=np.uint8)
    for t in sorted({FICHA[k]["tramo"] for k in claves}):
        rgb = tira(t)
        for i, k in enumerate(claves):
            if FICHA[k]["tramo"] == t:
                x[i] = recortar(rgb, FICHA[k])
    return x


def mascaras(claves):
    def bloque(tipo):
        return np.stack([np.asarray(Image.open(DATOS / tipo / f"{k}.png")) == 255 for k in claves])
    return bloque("referencia"), bloque("valida")


def validar_propuesta(f):
    for clave, minimo, limite in (("trazos", 2, 255), ("exclusiones", 3, 256)):
        if not isinstance(f[clave], list):
            raise ValueError(f"{clave} debe ser una lista")
        for puntos in f[clave]:
            a = np.asarray(puntos)
            if (a.ndim != 2 or a.shape[1] != 2 or len(a) < minimo
                    or not np.issubdtype(a.dtype, np.number) or not np.isfinite(a).all()
                    or a.min() < 0 or a.max() > limite):
                raise ValueError(f"Coordenadas incorrectas en {clave}")


def dibujar(f):
    validar_propuesta(f)
    zona = Image.new("L", (256, 256))
    lapiz = ImageDraw.Draw(zona)
    lapiz.rectangle((16, 16, 239, 239), fill=255)
    for poligono in f["exclusiones"]:
        lapiz.polygon([(round(x), round(y)) for x, y in poligono], fill=0)
    eje = np.zeros((256, 256), bool)
    for trazo in f["trazos"]:
        for (x, y), (u, v) in zip(trazo, trazo[1:]):
            eje[line(round(y), round(x), round(v), round(u))] = True
    valida = np.asarray(zona) == 255
    # Las primeras 28 fichas también usaban los bordes variables del pavimento.
    if f.get("recortar_al_firme"):
        g = geometria(f["tramo"])
        y = f["fila"]
        xs = np.arange(256) + f["columna"]
        valida &= (xs >= g["izq"][y:y+256, None]) & (xs < g["der"][y:y+256, None])
    return eje, valida


def convertir(f, radio=1.5):
    eje, zona = dibujar(f)
    ref = (distance_transform_edt(~eje) <= radio) & zona if eje.any() else eje
    if not zona.any() or (f["trazos"] and not ref.any()):
        raise ValueError(f"Revisar zona o trazos de {f.get('id', 'la propuesta')}")
    return ref, zona


def comprobar():
    assert len(FICHA) == len(CASOS) == 99
    for a, b in combinations(CASOS, 2):
        if a["tramo"] == b["tramo"]:
            assert abs(a["fila"]-b["fila"]) >= 256 or abs(a["columna"]-b["columna"]) >= 256
    for c in CASOS:
        assert c["tramo"] in GRUPOS[c["particion"]]
        assert c["lote"] != "activo" or c["particion"] == "train"
        r, v = convertir(c)
        y, z = mascaras([c["id"]])
        assert np.array_equal(r, y[0]) and np.array_equal(v, z[0]), c["id"]
    return {p: len(ids(p)) for p in GRUPOS}
