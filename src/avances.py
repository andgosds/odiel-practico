"""Comparaciones sobre la prueba histórica. Cada gráfica usa los resultados del piloto."""
import csv
import numpy as np
import matplotlib.pyplot as plt
from . import datos as d
from .figuras import TINTA, VERDE, AZUL, OCRE, numero, panel, encima


def formato(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E1E9ED")
    ax.tick_params(length=0, pad=6)
    ax.spines["left"].set_visible(False)


def portada(ensayos, resultado):
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.65))
    fig.subplots_adjust(left=.055, right=.985, bottom=.16, top=.74, wspace=.21)
    for ax, campo, titulo, color in zip(axs, ["dice", "mae"],
            ["Coincidencia de las máscaras · Dice ↑", "Error de longitud · metros por recorte ↓"],
            [VERDE, AZUL]):
        v = [np.mean([e[campo] for e in ensayos if e["n"] == n]) for n in (0,12,24,34,54)]
        v.append(resultado[campo])
        x = np.arange(6)
        formato(ax)
        ax.set_title(titulo, loc="left", fontsize=12, pad=13)
        ax.set_xticks(x, ["Sin ajuste", "12", "24", "34", "54", "Trío"])
        ax.set_xlim(-.48, 5.48)
        ax.set_ylim((.49, .797) if campo=="dice" else (0, .45))
        ax.fill_between(x, v, color=color, alpha=.06)
        ax.plot(x[:5], v[:5], color=color, linewidth=2.7)
        ax.plot(x[4:], v[4:], color=color, linewidth=2.5, linestyle="--")
        for i, val in enumerate(v):
            ax.scatter(i, val, color=color if i!=5 else TINTA, edgecolors="white", s=95, zorder=3)
            offset = (-4,-19) if campo=="dice" and i==0 else (0,11)
            ax.annotate(numero(val,3), (i,val), xytext=offset, textcoords="offset points",
                        ha="center", color=color if i!=5 else TINTA, weight="bold", fontsize=10)
    fig.text(.01,.92,"U-Net++    /    Mismos 23 recortes de prueba en todas las etapas",
             fontsize=13, weight="bold", color=TINTA)
    fig.text(.055,.016,"12 a 54: recortes de entrenamiento · media de tres semillas.      Trío: una máscara combinada por imagen.",
             color=TINTA, fontsize=10)
    return fig


def composicion():
    fig, axs = plt.subplots(1,2,figsize=(10.5,3.2),layout="constrained")
    for ax, grupos, nombres, titulo in [
        (axs[0], [[c for c in d.CASOS if c["lote"]==t and c["particion"]=="train"]
                  for t in ("base","activo")], ["Base","Activo"], "Cómo crece el entrenamiento"),
        (axs[1], [[c for c in d.CASOS if c["particion"]==t] for t in ("train","val","test")],
         ["Entrenamiento","Validación","Prueba"], "Destino de los 99 recortes")]:
        for j, (etiqueta, color, pos) in enumerate([("Con trazo",VERDE,True),("Control",AZUL,False)]):
            nums = [sum(bool(c["trazos"])==pos for c in g) for g in grupos]
            bars = ax.barh(np.arange(len(grupos))+.32*j, nums, .29, label=etiqueta, color=color)
            ax.bar_label(bars, padding=4, weight="bold")
        ax.set_yticks(np.arange(len(grupos))+.16,nombres)
        ax.invert_yaxis()
        ax.set_title(titulo,loc="left",pad=12)
        ax.set_xlim(0, max(map(len,grupos))*.8)
        ax.spines["left"].set_visible(False)
        ax.tick_params(length=0)
        ax.grid(axis="x",alpha=.12)
        ax.set_axisbelow(True)
        ax.legend(ncol=2,loc="upper left",bbox_to_anchor=(0,-.1),frameon=False)
    return fig


def modelos():
    def leer(nombre):
        with (d.RES/nombre).open(encoding="utf-8") as f:
            return {r["nombre"]: r for r in csv.DictReader(f) if r["inicio"]=="oficial"}
    antes, despues = leer("congeladas.csv"), leer("ajuste34.csv")
    fig, axs = plt.subplots(1, 2, figsize=(10.8, 3.4), layout="constrained")
    for ax, campo, titulo in zip(axs, ("prueba_dice","prueba_mae_m"), ("Dice ↑","MAE por recorte (m) ↓")):
        x = np.arange(len(antes))
        for offset, datos, k, nombre, color in [(-.19,antes,campo,"Sin ajuste", "#94AAB6"),
                (.19,despues,campo+"_media","Con 34 recortes",VERDE)]:
            vals = [float(datos[red][k]) for red in antes]
            bars = ax.bar(x+offset, vals, .36, label=nombre, color=color)
            ax.bar_label(bars, labels=[numero(v,3) for v in vals], fontsize=8, padding=2)
        ax.set_xticks(x, list(antes),fontsize=9)
        ax.set_ylim(0, .86 if campo=="prueba_dice" else .70)
        ax.set_title(titulo, loc="left")
        ax.legend(loc="upper center", bbox_to_anchor=(.5,-.13), ncol=2,frameon=False)
        formato(ax)
    plt.show()


def efecto_activo(ensayos, cache, y):
    from .piloto import evaluar
    fig, axs = plt.subplots(1, 2, figsize=(10.2, 3.25), layout="constrained")
    for ax, clave, titulo in zip(axs, ["mae_pos","falsos"],
            ["Error en positivos · m por recorte ↓","Falsas alarmas · m en 11 controles ↓"]):
        for j, n in enumerate((34,54)):
            valores = [evaluar(cache[f"m{n}_{e['semilla']}"],y)[clave] for e in ensayos if e["n"]==n]
            bars = ax.bar(np.arange(3)+j*.34, valores, .32, color=["#92A8B5",VERDE][j],
                          label=["34 de base", "34 + 20 activos"][j])
            ax.bar_label(bars,labels=[numero(x,3) for x in valores],padding=3,fontsize=9)
        ax.set_xticks(np.arange(3)+.17,["Semilla 42","Semilla 43","Semilla 44"])
        ax.set_title(titulo,loc="left")
        ax.set_ylim(0,ax.get_ylim()[1]*1.14)
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.13),ncol=2,frameon=False)
        formato(ax)
    plt.show()


def calibracion(puntos, elegido):
    fig, axs = plt.subplots(1,2, figsize=(10, 3.1),layout="constrained")
    for ax, campo, color, titulo in zip(axs, ("J","mae"), (VERDE, AZUL),
            ("Objetivo J en validación ↑","MAE en validación (m) ↓")):
        formato(ax)
        x = [r["umbral"] for r in puntos]
        ax.plot(x,[r[campo] for r in puntos],".-",color=color,lw=2,ms=8)
        ax.set_title(titulo,loc="left")
        ax.axvline(elegido["umbral"], color=OCRE, linestyle="--")
        ax.scatter(elegido["umbral"], elegido[campo], s=85, color=OCRE,zorder=3,edgecolors="white")
        ax.set_xlabel("Umbral")
        ax.set_xticks([.05,.2,.35,.5,.65,.8,.95])
        ax.text(.99,1.05,"u = "+numero(elegido["umbral"]),transform=ax.transAxes,
                ha="right",color=OCRE,weight="bold")
    plt.show()


def contraste(cache, final, y):
    from .piloto import evaluar
    individual = [evaluar(cache[f"m54_{s}"],y) for s in (42,43,44)]
    conjunto = evaluar(final,y)
    fig, axs = plt.subplots(1,3,figsize=(10.6,2.7),layout="constrained")
    for ax, campo, titulo in zip(axs,["mae","mae_pos","falsos"],
            ["MAE total (m)","MAE en positivos (m)","Metros en controles"]):
        base = np.mean([r[campo] for r in individual])
        vals = [base,conjunto[campo]]
        barras = ax.bar(["Media individual","Trío"],vals,color=[AZUL,VERDE],width=.58)
        ax.bar_label(barras,labels=[numero(v,3) for v in vals],padding=3,weight="bold")
        ax.set_ylim(0,1.3*max(vals))
        ax.set_title(titulo, loc="left")
        formato(ax)
    plt.show()


def aumento(foto, ref):
    # Un giro y cambio de iluminación deterministas para poder seguir la misma grieta.
    girada = np.rot90(foto)
    nueva = np.uint8(np.rint(255 * (girada.astype(float)/255)**1.15))
    fig, axs = plt.subplots(1, 3, figsize=(8.8,3.3),layout="constrained")
    panel(axs[0],encima(foto,ref),"Imagen y etiqueta")
    panel(axs[1],encima(girada,np.rot90(ref)),"Giro conjunto de 90°")
    panel(axs[2],encima(nueva,np.rot90(ref)),"Cambio de luz solo en RGB")
    plt.show()
