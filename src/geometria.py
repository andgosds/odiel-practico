"""Medida del eje en píxeles o sobre coordenadas UTM."""
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
C = 256

def mascara_firme(g, ancho, margen=0):
    x = np.arange(ancho)
    a, b = g['izq'][:, None] + margen, g['der'][:, None] - margen
    assert margen >= 0 and np.all((0 <= a) & (a < b) & (b <= ancho))
    return (x >= a) & (x < b)


def utm(g, fila, columna, hojas, escala):
    d = columna - C
    x = g['x'][fila] + g['nx'][fila] * d
    y = g['y'][fila] + g['ny'][fila] * d
    h = hojas[g['hoja']] if 'hoja' in g else dict(este=0, norte=0)
    return np.stack((h['este'] + escala * x, h['norte'] - escala * y), axis=-1)


def medir(p, umbral, g=None, minimo=.15, *, hojas=None, escala=0.0101359):
    eje = skeletonize(p >= umbral)
    etiquetas, n = ndi.label(eje, structure=np.ones((3, 3)))
    r, c = np.nonzero(eje)
    bloques = []
    for dr, dc in [(0, 1), (1, 0), (1, 1), (1, -1)]:
        ok = (r + dr < eje.shape[0]) & (c + dc >= 0) & (c + dc < eje.shape[1])
        a, b = r[ok], c[ok]
        hay = eje[a + dr, b + dc]
        if dr and dc:
            hay &= ~(eje[a + dr, b] | eje[a, b + dc])
        a, b = a[hay], b[hay]
        bloques.append(np.column_stack([a, b, a + dr, b + dc]))
    if not bloques:
        return dict(m=0.0, n=0, sin_filtro_m=0.0, eje=np.zeros_like(eje), pares=np.empty((0, 2, 2)))
    rr, cc, ss, dd = np.vstack(bloques).T
    if g is None:
        a = np.column_stack([cc, -rr]) * escala
        b = np.column_stack([dd, -ss]) * escala
    else:
        a = utm(g, rr, cc, hojas, escala)
        b = utm(g, ss, dd, hojas, escala)
    pares = np.stack([a, b], axis=1)
    distancias = np.linalg.norm(pares[:, 1] - pares[:, 0], axis=1)
    ids = etiquetas[rr, cc]
    largos = np.bincount(ids, weights=distancias, minlength=n + 1)
    conservar = (largos >= minimo) & (largos > 0)
    valido = conservar[ids]
    return dict(m=float(largos[conservar].sum()), n=int(conservar.sum()),
                sin_filtro_m=float(largos.sum()), pares=pares[valido],
                eje=conservar[etiquetas])

def longitud_m(mascara, escala):
    eje = skeletonize(mascara)
    rectos = np.count_nonzero(eje[1:] & eje[:-1]) + np.count_nonzero(eje[:, 1:] & eje[:, :-1])
    a, b, c, d = eje[:-1, :-1], eje[:-1, 1:], eje[1:, :-1], eje[1:, 1:]
    diagonales = np.count_nonzero((a & d & ~b & ~c) | (b & c & ~a & ~d))
    return float((rectos + np.sqrt(2) * diagonales) * escala)

