"""Métricas y ejecución opcional en PyTorch. El modo guiado solo utiliza NumPy."""
import csv
import numpy as np
from . import datos as d
from .geometria import longitud_m, mascara_firme, medir, utm


def evaluar(pred, y):
    """Aquí las dos máscaras ya están recortadas a la zona válida."""
    vp = np.count_nonzero(pred & y)
    fp = np.count_nonzero(pred & ~y)
    fn = np.count_nonzero(~pred & y)
    dice = 2*vp / max(1, 2*vp + fp + fn)
    referencia, salida = [np.array([longitud_m(m, d.ESCALA) for m in lote])
                          for lote in (y, pred)]
    positivos = referencia > 0
    error = np.abs(salida - referencia)
    mae = error.mean()
    return dict(dice=dice, mae=mae, mae_pos=error[positivos].mean(),
                falsos=salida[~positivos].sum(), controles=int((pred.any((1, 2)) & ~positivos).sum()),
                J=dice - mae/referencia[positivos].mean())


def calibrar(prob, y, valida):
    filas = [dict(umbral=float(u), **evaluar((prob >= np.float32(u)) & valida, y))
             for u in np.arange(5, 100, 5)/100]
    return max(filas, key=lambda f: f["J"])


def red_desde(nombre):
    from . import red
    net = red.UNetPP()
    estado = red.torch.load(d.RAIZ / "pesos" / nombre, map_location="cpu", weights_only=True)
    net.load_state_dict(estado)
    # Como en el piloto, se mantienen fijas las estadísticas de BatchNorm (lote 2).
    return net.to(red.DISPOSITIVO).eval()


def ajustar(semilla, epocas, paso, claves=None):
    """Práctica: ajusta y selecciona por validación sin acceder a la prueba."""
    from . import red
    torch = red.torch
    claves = d.ids("train") if claves is None else list(claves)
    if not claves or not set(claves) <= set(d.ids("train")) or epocas < 1:
        raise ValueError("Se necesita al menos una época y solo datos de entrenamiento")
    torch.manual_seed(semilla)
    rng = np.random.default_rng(semilla)
    net = red_desde("inicial.pt")
    opt = torch.optim.Adam(net.parameters(), lr=5e-5)
    x = d.fotos(claves)
    y, _ = d.mascaras(claves)
    xv = d.fotos(d.ids("val"))
    yv, vv = d.mascaras(d.ids("val"))
    mejor, historia = None, []
    ruta = d.SALIDA / f"ajuste_{semilla}.pt"
    for epoca in range(1, epocas+1):
        orden = rng.permutation(len(x))
        errores = []
        for i in range(0, len(x), 2):
            lote = [red.aumentar(x[j], y[j], rng) for j in orden[i:i+2]]
            imgs, refs = map(np.stack, zip(*lote))
            tensor = torch.as_tensor(refs, device=red.DISPOSITIVO, dtype=torch.float32)
            errores.append(paso(net, opt, red.entrada(imgs), tensor))
        punto = calibrar(red.predecir(net, xv), yv, vv)
        historia.append(dict(epoca=epoca, perdida_train=float(np.mean(errores)),
                             objetivo=punto["J"], umbral=punto["umbral"]))
        if mejor is None or punto["J"] > mejor["J"]:
            mejor = dict(epoca=epoca, **punto)
            torch.save(dict(estado=net.state_dict(), umbral=punto["umbral"],
                            epoca=epoca, semilla=semilla, ids=claves), ruta)
    return historia, mejor, ruta


def predecir_activos(rgb, tiras=False):
    from . import red
    predecir = red.unir if tiras else red.predecir
    for s in (42, 43, 44):
        yield predecir(red_desde(f"activo_{s}.pt"), rgb)


def ruta_completa(umbral=0.35):
    """Inferencia en ventanas solapadas de las siete tiras completas."""
    salida = {}
    for tramo in d.GEO["tramos"]:
        rgb = d.tira(tramo)
        prob = sum(predecir_activos(rgb, tiras=True))/3
        firme = mascara_firme(d.geometria(tramo), 512)
        salida[tramo] = (prob >= np.float32(umbral)) & firme
    return salida


def inventario(mascaras):
    filas, ejes = [], {}
    for tramo, mask in mascaras.items():
        g = d.geometria(tramo)
        m = medir(mask, 0.5, g, minimo=0, hojas=d.GEO["hojas"], escala=d.ESCALA)
        ejes[tramo] = m["pares"]
        centro = utm(g, np.arange(len(mask)), 256, d.GEO["hojas"], d.ESCALA)
        longitud = np.linalg.norm(np.diff(centro, axis=0), axis=1).sum()
        filas.append((tramo, float(longitud), m["n"], m["m"]))
    with (d.SALIDA/"inventario.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["tramo", "recorrido_m", "componentes", "candidatos_m"])
        w.writerows(filas)
    with (d.SALIDA/"ejes_25829.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["tramo", "este_1", "norte_1", "este_2", "norte_2"])
        for tramo, pares in ejes.items():
            w.writerows((tramo, *a, *b) for a, b in pares)
    return filas, ejes
