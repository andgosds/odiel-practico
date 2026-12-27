"""Vistas para inspeccionar los recortes, sus máscaras y los resultados."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
from scipy.ndimage import map_coordinates
from skimage.morphology import skeletonize
from . import datos as d
from .geometria import longitud_m, utm

TINTA, VERDE, AZUL, OCRE = "#153047", "#00776D", "#3264AF", "#B54A22"
CIAN, ORO = "#29F3D0", "#FFD351"
plt.rcParams.update({"figure.dpi": 105, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#B3C3CD", "font.size": 10, "text.color": TINTA,
                     "axes.titlecolor": TINTA, "axes.labelcolor": TINTA, "axes.titleweight": "bold",
                     "axes.titlesize": 11, "xtick.color": TINTA, "ytick.color": TINTA,
                     "figure.facecolor": "white", "savefig.facecolor": "white"})


def numero(x, dec=2):
    return f"{x:.{dec}f}".replace(".", ",")


def encima(im, m, color=CIAN):
    rgb = np.asarray(im).copy()
    rgb[m] = np.round(np.array(plt.matplotlib.colors.to_rgb(color))*255).astype("uint8")
    return rgb


def panel(ax, im, titulo=""):
    ax.imshow(im, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax.set_title(titulo, pad=8)
    ax.set_axis_off()


def galeria(pares, ancho=10):
    fig, axs = plt.subplots(1, len(pares), figsize=(ancho, ancho/len(pares)+.35),
                            layout="constrained", squeeze=False)
    for ax, (nombre, im) in zip(axs[0], pares):
        panel(ax, im, nombre)
    plt.show()


def origen():
    hoja = np.array(Image.open(d.DATOS/"hoja.png"))
    origen = d.leer(d.DATOS/"origen.json")
    g = d.geometria("T01")
    filas = slice(1156, 1668)
    # Muestreo perpendicular al eje por fila. El centro del píxel está a medio píxel.
    x, y = [g[k][filas, None] + g["n"+k][filas, None]*(np.arange(512)-256)
            - origen[k] - .5 for k in ("x", "y")]
    recta = np.stack([map_coordinates(c, [y, x], order=1) for c in hoja.transpose(2, 0, 1)], axis=-1)
    foto = recta[128:384, 146:402]
    assert np.abs(foto.astype(int)-d.fotos(["T01-1284"])[0]).max() <= 1
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.8), layout="constrained")
    panel(axs[0], hoja, "1   Ortofoto  ·  T01")
    for i in [0, -1]:
        axs[0].plot(x[i], y[i], color=ORO, lw=1.6)
        axs[0].plot(x[:, i], y[:, i], color=ORO, lw=1.6)
    panel(axs[1], recta, "2   Carril rectificado")
    axs[1].add_patch(Rectangle((146, 128), 256, 256, ec=ORO, lw=1.8, fill=False))
    panel(axs[2], foto, "3   Recorte  ·  256 × 256")
    plt.show()
    return foto


def linea(ax, x, y, titulo, color, epoca):
    ax.plot(x, y, lw=2, color=color)
    ax.axvline(epoca, color=OCRE, ls="--", lw=1.3)
    ax.set_title(titulo, loc="left")
    ax.set_xlabel("Época")
    ax.grid(axis="y", alpha=.18)
    ax.text(.99, 1.04, f"Época {epoca}", color=OCRE, ha="right", transform=ax.transAxes)


def aprendizaje(historia):
    h = [f for f in historia if f["epoca"]]
    x = [f["epoca"] for f in h]
    ganadora = max(h, key=lambda f: f["objetivo"])["epoca"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 2.8), layout="constrained")
    linea(axs[0], x, [f["perdida_train"] for f in h], "Entrenamiento  ·  pérdida ↓", AZUL, ganadora)
    linea(axs[1], x, [f["objetivo"] for f in h], "Validación  ·  J ↑", VERDE, ganadora)
    plt.show()


def progreso(ensayos, resultado):
    nombres = ["Inicial", "12", "24", "34", "54", "Trío"]
    fig, axs = plt.subplots(1, 2, figsize=(10.6, 3.1), layout="constrained")
    for ax, campo, titulo, color in zip(axs, ["dice", "mae"],
            ["Dice  ·  mayor es mejor", "MAE (m por recorte)  ·  menor es mejor"], [VERDE, AZUL]):
        puntos = [[e[campo] for e in ensayos if e["n"] == n] for n in (0, 12, 24, 34, 54)]
        puntos.append([resultado[campo]])
        valores = [np.mean(p) for p in puntos]
        ax.bar(nombres, valores, color=["#A0B1BC"] + [color]*4 + [TINTA], width=.73)
        for i, valor in enumerate(valores):
            ax.text(i, valor+max(valores)*.03, numero(valor, 3), ha="center",
                    fontsize=9, weight="bold")
        ax.set_ylim(0, max(valores)*1.21)
        ax.set_title(titulo, loc="left")
        ax.grid(axis="y", alpha=.14)
        ax.set_axisbelow(True)
        ax.set_xlabel("Recortes de entrenamiento")
    plt.show()


def secuencia(clave, cache, final, semilla=44):
    """Un único encuadre y escala en todas las columnas. La máscara no se dilata."""
    i = d.ids("test").index(clave)
    im = d.fotos([clave])[0]
    ref = d.mascaras([clave])[0][0]
    mascaras = [ref, cache["m0_0"][i]] + [cache[f"m{n}_{semilla}"][i] for n in (12, 24, 34, 54)] + [final[i]]
    titulos = ["Referencia", "Inicial", "12", "24", "34", "34 + 20", "Trío"]
    centro = int(np.median(np.where(ref)[0])) if ref.any() else 128
    region = slice(max(0, min(144, centro-56)), max(0, min(144, centro-56))+112)
    fig, axs = plt.subplots(3, 7, figsize=(11.7, 3.32))
    fig.subplots_adjust(left=.01, right=.99, top=.78, bottom=.11, wspace=.04, hspace=.04)
    fig.text(.01, .94, f"{clave}    /    mismo detalle del firme   ·   semilla {semilla} en los ajustes individuales",
             fontsize=11, weight="bold")
    x = int(np.clip(np.median(np.where(ref)[1]), 32, 224)) if ref.any() else 128
    c = int(np.clip(centro, 14, 242))
    detalle = np.s_[c-14:c+14, x-32:x+32]
    for j, (m, nombre) in enumerate(zip(mascaras, titulos)):
        panel(axs[0,j], encima(im, m, ORO if j == 0 else CIAN)[region], nombre)
        panel(axs[1,j], m[region])
        ax = axs[2,j]
        comparacion = np.full((256,256,3), (20, 40, 59), dtype="uint8")
        comparacion[m & ref] = [244, 249, 253]
        comparacion[~m & ref] = [255, 190, 45]
        comparacion[m & ~ref] = [239, 97, 158]
        panel(ax, comparacion[detalle])
        ax.text(.5, -.11, numero(longitud_m(m, d.ESCALA))+" m", transform=ax.transAxes,
                ha="center", va="top", fontsize=10, weight="bold")
    plt.show()


def controles(cache, final):
    fig, axs = plt.subplots(2, 4, figsize=(9.4, 5.1), layout="constrained")
    for fila, clave in enumerate(["T07-4504", "T07-1534"]):
        i = d.ids("test").index(clave)
        im = d.fotos([clave])[0]
        panel(axs[fila,0], im, clave)
        for ax, m, t in zip(axs[fila,1:], [cache["m54_44"][i], final[i], d.mascaras([clave])[0][0]],
                            ["Semilla 44", "Trío", "Referencia"]):
            panel(ax, encima(im, m, ORO if t == "Referencia" else CIAN),
                  f"{t} · {numero(longitud_m(m, d.ESCALA))} m")
    plt.show()


def eje_y_metros(im, m):
    eje = skeletonize(m)
    r, c = np.where(m)
    if not len(r):
        print("El modelo no ha señalado píxeles en este recorte.")
        return
    x, y = np.clip([int(np.median(c)), int(np.median(r))], 34, 222)
    zoom = np.s_[y-34:y+34, x-34:x+34]
    galeria([("Detección", encima(im, m)), ("Detalle de la máscara", m[zoom]),
             ("Eje de un píxel", encima(im, eje, ORO)[zoom])], 8.6)


def mapa(filas, ejes):
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.7, 4.0), width_ratios=(1, 1.65), layout="constrained")
    for j, (t, _, _, m) in enumerate(filas):
        g = d.geometria(t)
        xy = utm(g, np.arange(len(g["x"])), 256, d.GEO["hojas"], d.ESCALA)
        # Desplazar el origen mantiene metros reales y facilita leer los ejes.
        xy -= [681000, 4121000]
        a.plot(*xy.T, color=TINTA, lw=2)
        pts = ejes[t][:, 0, :] - [681000, 4121000]
        a.scatter(*pts.T, s=5, color=OCRE, zorder=3)
        a.annotate(t, xy.mean(axis=0), xytext=(-30, 2) if t == "T05" else (8, 0),
                   textcoords="offset points", weight="bold")
        b.barh(t, m, height=.59, color=VERDE)
        b.text(m+.4, j, numero(m)+" m", va="center", weight="bold")
    a.set_aspect("equal", adjustable="datalim")
    a.margins(x=.22, y=.07)
    a.set_title("Ejes detectados · UTM 29N", loc="left")
    a.set(xlabel="Este − 681 000 (m)", ylabel="Norte − 4 121 000 (m)")
    b.set_title("Metros candidatos por tramo", loc="left")
    b.set_xlim(0, max(r[-1] for r in filas)*1.31)
    b.invert_yaxis()
    for ax in (a, b):
        ax.grid(alpha=.15)
        ax.set_axisbelow(True)
    plt.show()


def revisiones():
    fig, axs = plt.subplots(2, 3, figsize=(8.5, 5.7), layout="constrained")
    anteriores = {c["id"]: c for c in d.leer(d.DATOS/"anteriores.json")}
    for i, viejo in enumerate([anteriores["T05-650"], anteriores["T05-1200"]]):
        clave = viejo["id"]
        im = d.fotos([clave])[0]
        antes = d.convertir(viejo)[0]
        ahora = d.convertir(d.FICHA[clave])[0]
        panel(axs[i,0], im, clave)
        panel(axs[i,1], encima(im, antes, ORO), "Primera versión")
        panel(axs[i,2], encima(im, ahora), "Tras la revisión")
    plt.show()
