"""U-Net++ y operaciones de referencia del piloto. Véase la procedencia en README.md."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from skimage.morphology import skeletonize

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.use_deterministic_algorithms(True)
LOTE = 2
DISPOSITIVO = torch.device("cuda" if torch.cuda.is_available() and not os.getenv("ODIEL_CPU") else "cpu")

class BloqueConv(nn.Module):
    def __init__(self, entrada, salida):
        super().__init__()
        capas = []
        for canales in (entrada, salida):
            capas += [nn.Conv2d(canales, salida, 3, padding=1, bias=False),
                      nn.BatchNorm2d(salida), nn.ReLU(inplace=True)]
        self.block = nn.Sequential(*capas)

    def forward(self, x):
        return self.block(x)


class UNetPP(nn.Module):
    """U-Net++ con conexiones anidadas; mismos nombres que los pesos publicados."""

    def __init__(self):
        super().__init__()
        for nivel in range(5):
            ancho = 32 * 2**nivel
            for paso in range(5 - nivel):
                entrada = (3 if nivel == 0 else ancho // 2) if paso == 0 else (paso + 2) * ancho
                self.add_module(f'conv{nivel}_{paso}', BloqueConv(entrada, ancho))
        self.final = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        nodos = {}
        for nivel in range(5):
            if nivel:
                x = F.max_pool2d(nodos[nivel - 1, 0], 2)
            nodos[nivel, 0] = getattr(self, f'conv{nivel}_0')(x)
            for paso in range(1, nivel + 1):
                i = nivel - paso
                detalle = [nodos[i, j] for j in range(paso)]
                contexto = F.interpolate(nodos[i + 1, paso - 1], scale_factor=2,
                                         mode='bilinear', align_corners=True)
                nodos[i, paso] = getattr(self, f'conv{i}_{paso}')(
                    torch.cat([*detalle, contexto], dim=1))
        return self.final(nodos[0, 4])

def entrada(rgb):
    x = torch.as_tensor(np.ascontiguousarray(rgb), device=DISPOSITIVO).permute(0, 3, 1, 2)
    return x.contiguous().float() / 255


def perdida(z, y):
    bce = F.binary_cross_entropy_with_logits(z, y)
    p = z.sigmoid()
    dice = (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
    return bce + (1 - dice)

@torch.inference_mode()
def predecir(red, rgb, lote=LOTE):
    salida = np.empty(rgb.shape[:3], dtype=np.float32)
    for i in range(0, len(rgb), lote):
        salida[i:i + lote] = red(entrada(rgb[i:i + lote]))[:, 0].sigmoid().cpu().numpy()
    return salida


@torch.inference_mode()
def unir(red, rgb, lote=LOTE):
    """Ventanas 512×512 con solape de 128 filas y peso de Hann."""
    n = len(rgb)
    inicios = [*range(0, n - 512, 384), n - 512]
    ventana = np.maximum(.05, np.hanning(512)).astype('float32')[:, None]
    suma = np.zeros((n, 512), dtype='float32')
    pesos = np.zeros((n, 1), dtype='float32')
    for j in range(0, len(inicios), lote):
        grupo = inicios[j:j + lote]
        fotos = np.stack([rgb[i:i + 512] for i in grupo])
        prob = red(entrada(fotos))[:, 0].sigmoid().cpu().numpy()
        for i, p in zip(grupo, prob):
            suma[i:i + 512] += ventana * p
            pesos[i:i + 512] += ventana
    assert (pesos > 0).all() and np.isfinite(suma).all()
    return np.clip(suma / pesos, 0, 1)

def aumentar(rgb, mascara, rng):
    """Simetrías del cuadrado y cambios suaves de iluminación."""
    k = int(rng.integers(0, 4))
    img = np.rot90(rgb, k)
    ref = np.rot90(mascara, k)
    if rng.random() < .5:
        img = np.flip(img, axis=1)
        ref = np.flip(ref, axis=1)
    if rng.random() < .5:
        img = np.flip(img, axis=0)
        ref = np.flip(ref, axis=0)
    x = img.astype('float32') / 255
    gamma = float(rng.uniform(.85, 1.15))
    ganancia = float(rng.uniform(.9, 1.1))
    x = np.clip((x ** gamma) * ganancia, 0, 1)
    return np.uint8(np.rint(x * 255)), np.ascontiguousarray(ref)

