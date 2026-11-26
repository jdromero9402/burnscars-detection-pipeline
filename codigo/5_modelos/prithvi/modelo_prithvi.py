"""
modelo_prithvi.py — Prithvi-EO-2.0 + UperNet con la MISMA interfaz que los
modelos de models.py, para entrenarlo con el protocolo de los tradicionales.
Define también SegGFM, el envoltorio que comparte con modelo_clay.py.

Los tres modelos tradicionales salen de models.crear_modelo() y devuelven un
tensor de logits (N, 1, H, W): una sola salida binaria con sigmoide, sobre la
que actúan SegLoss (focal + Dice por lote) y SegMetrics. Aquí se arma Prithvi
con la fábrica de TerraTorch y se envuelve para que devuelva exactamente lo
mismo. Así train_gfm.py reutiliza la pérdida, la evaluación, la selección
del epoch y la calibración del umbral de train.py sin tocarlas.

Qué cambia respecto a los tradicionales, y por qué (solo lo que el modelo exige):
- 6 bandas, no 7: Prithvi se preentrenó con B02-B07 de HLS (blue, green, red,
  nir, swir1, swir2). La banda coastal de las teselas se descarta.
- Normalización con la media/desviación de PREENTRENAMIENTO (config.json de HF,
  unidades x10000, divididas entre 10000 porque las teselas están en
  reflectancia 0-1). El patch embedding aprendió con esa escala.
  Con --norm dataset se usa stats.json (bandas 1-6), como los tradicionales.
- Pesos preentrenados en el encoder (es el objeto de la comparación); el
  decoder UperNet y la cabeza se inicializan al azar con la semilla de la corrida.

Arquitectura (la del YAML de TerraTorch de la primera versión, que no se usó en la tesis):
  backbone  prithvi_eo_v2_300_tl, 1 frame, parche 16, 224 px     [Prithvi]
  necks     SelectIndices [5,11,17,23] -> ReshapeTokensToImage
            -> LearnedInterpolateToPyramidal                     [burn_scars IBM]
  decoder   UperNet 256 canales, sin scale_modules               [Kaushik / adapt.]
  cabeza    [128, 64], dropout 0.1, num_classes=1                [Kaushik / adapt.]
Única diferencia con el YAML: num_classes=1 (sigmoide) en vez de 2 (softmax),
para que pérdida y métricas sean las mismas de los tradicionales.

Verificado contra el código fuente de TerraTorch 1.1.
"""

import numpy as np
import torch
import torch.nn as nn

# Bandas de las teselas (orden de teselar_dataset.py) y las que usa Prithvi.
BANDAS_TESELA = ["COASTAL_AEROSOL", "BLUE", "GREEN", "RED", "NIR_NARROW", "SWIR_1", "SWIR_2"]
BANDAS_PRITHVI = ["BLUE", "GREEN", "RED", "NIR_NARROW", "SWIR_1", "SWIR_2"]
IDX_BANDAS = [BANDAS_TESELA.index(b) for b in BANDAS_PRITHVI]      # [1..6]

# Media y desviación de preentrenamiento de Prithvi-EO-2.0 (PRITHVI_V2_MEAN/STD
# de terratorch, = config.json de HF), en reflectancia 0-1.
MEDIA_PREENT = [0.1087, 0.1342, 0.1433, 0.2734, 0.1958, 0.1363]
DESV_PREENT = [0.2248, 0.2179, 0.2178, 0.1850, 0.1242, 0.1049]

# Índices de los bloques que alimentan el decoder: cuartos de la profundidad.
INDICES_NECK = {"prithvi_eo_v2_300_tl": [5, 11, 17, 23], "prithvi_eo_v2_300": [5, 11, 17, 23],
                "prithvi_eo_v2_100_tl": [2, 5, 8, 11], "prithvi_eo_v2_100": [2, 5, 8, 11]}


class SegGFM(nn.Module):
    """Envuelve el PixelWiseModel de TerraTorch (Prithvi o Clay): entra
    (N, 6, H, W) ya normalizado y sale (N, 1, H, W) de logits, igual que los
    modelos de smp.

    Con num_classes=1 TerraTorch aplasta el canal y devuelve (N, H, W), por eso
    el unsqueeze."""

    def __init__(self, red):
        super().__init__()
        self.red = red

    @property
    def encoder(self):
        return self.red.encoder

    def forward(self, x):
        salida = self.red(x).output
        if salida.dim() == 3:
            salida = salida.unsqueeze(1)
        return salida


def crear_prithvi(backbone="prithvi_eo_v2_300_tl", congelar=False, pretrained=True,
                  metadatos=False, usar_tiempo=True, usar_ubicacion=True):
    """Prithvi + UperNet con salida binaria de 1 canal.

    congelar=True deja el encoder sin gradiente (solo se entrenan necks,
    decoder y cabeza). metadatos=True arma SegGFMMeta: el modelo espera la
    entrada con 4 canales de metadatos (ver N_META) y se los pasa al encoder."""
    from terratorch.models import EncoderDecoderFactory

    if backbone not in INDICES_NECK:
        raise ValueError(f"backbone '{backbone}' no reconocido: {list(INDICES_NECK)}")
    red = EncoderDecoderFactory().build_model(
        task="segmentation",
        backbone=backbone,
        backbone_pretrained=pretrained,
        backbone_bands=BANDAS_PRITHVI,
        backbone_num_frames=1,
        necks=[{"name": "SelectIndices", "indices": INDICES_NECK[backbone]},
               {"name": "ReshapeTokensToImage"},
               {"name": "LearnedInterpolateToPyramidal"}],
        decoder="UperNetDecoder",
        decoder_channels=256,
        decoder_scale_modules=False,
        head_channel_list=[128, 64],
        head_dropout=0.1,
        num_classes=1,
        rescale=True,
    )
    if metadatos:
        enc = red.encoder
        if not (getattr(enc, "temporal_encoding", False) or getattr(enc, "location_encoding", False)):
            raise SystemExit(f"{backbone} no tiene codificación de fecha/ubicación: "
                             f"use una variante TL (p. ej. prithvi_eo_v2_300_tl)")
        coords_en_fp32(enc)
        modelo = SegGFMMeta(red, usar_tiempo, usar_ubicacion)
    else:
        modelo = SegGFM(red)
    if congelar:
        for p in modelo.encoder.parameters():
            p.requires_grad = False
    return modelo


def contar_parametros(modelo):
    """(total, entrenables). Igual que models.contar_parametros, sin importar smp."""
    total = sum(p.numel() for p in modelo.parameters())
    entrenables = sum(p.numel() for p in modelo.parameters() if p.requires_grad)
    return total, entrenables


def normalizacion(norm, stats=None):
    """(media, desv) de 7 valores, en el orden de BANDAS_TESELA, para el z-score
    que aplica BurnedAreaDataset ANTES de quitar la coastal.

    norm="preentrenamiento": las 6 bandas de Prithvi con la media/desv. de
    preentrenamiento; la coastal se descarta después, así que su valor no importa
    (se deja la de stats.json).
    norm="dataset": stats.json tal cual (lo que usan los tradicionales)."""
    if norm == "dataset":
        return list(stats["mean"]), list(stats["std"])
    if norm != "preentrenamiento":
        raise ValueError(f"norm '{norm}' no reconocida: preentrenamiento | dataset")
    media = [stats["mean"][0]] + MEDIA_PREENT
    desv = [stats["std"][0]] + DESV_PREENT
    return media, desv


PREFIJO_ENCODER = "red.encoder."


def estado_guardable(modelo, congelar, fp16=True):
    """state_dict para best.pt / ultimo.pt.

    fp16=True: los tensores float en fp16 (best.pt de ~1.2 GB a ~0.6 GB con 300M);
    se recarga en fp32 sin pasos extra.
    congelar=True: sin el encoder, que no cambia (son los pesos preentrenados y se
    reconstruyen al crear el modelo): best.pt queda en decenas de MB."""
    sd = modelo.state_dict()
    if congelar:
        sd = {k: v for k, v in sd.items() if not k.startswith(PREFIJO_ENCODER)}
    if fp16:
        sd = {k: (v.half() if torch.is_floating_point(v) else v) for k, v in sd.items()}
    return sd


def cargar_estado(modelo, sd):
    """Inverso de estado_guardable: si el estado no trae el encoder, el modelo debe
    haberse creado con los pesos preentrenados; cualquier otra clave faltante es error."""
    res = modelo.load_state_dict(sd, strict=False)
    faltan = [k for k in res.missing_keys if not k.startswith(PREFIJO_ENCODER)]
    if faltan or res.unexpected_keys:
        raise RuntimeError(f"estado incompatible: faltan {faltan[:5]}, "
                           f"sobran {res.unexpected_keys[:5]}")


def bandas_prithvi(img):
    """(C=7, H, W) numpy o tensor -> (6, H, W)."""
    return img[IDX_BANDAS] if isinstance(img, np.ndarray) else img[IDX_BANDAS, ...]


# ----------------------------------------------------------------------------
# Metadatos de fecha y ubicación (variante TL)
# ----------------------------------------------------------------------------
# Prithvi-EO-2.0-*-TL se preentrenó recibiendo, además de la imagen, la fecha de
# adquisición (año, día del año) y la ubicación (latitud, longitud del centro), con
# un mecanismo que los descartaba al azar para tolerar su ausencia. Las corridas
# principales no los usan; prithvi_metadatos.ipynb mide qué cambia si se usan.
#
# Para no tocar train.py, la evaluación, predecir.py ni analisis_tamano.py, los 4
# valores viajan como 4 canales CONSTANTES pegados a la imagen (DatasetGFM con
# metadatos): (N, 6 + 4, H, W). SegGFMMeta los separa y se los pasa al encoder.
N_META = 4      # anio, dia_anio, coord_1, coord_2 (por defecto latitud, longitud)


def coords_en_fp32(encoder):
    """Las codificaciones de fecha y ubicación son seno/coseno de valores grandes
    (el año ~2023). Con AMP, el einsum que las calcula correría en fp16 y perdería
    precisión (error de ~1 rad en sin(2023·w)). Se fuerzan a fp32 sin cambiar las
    claves del state_dict (se reemplaza solo el método forward de cada módulo)."""
    for nombre in ("temporal_embed_enc", "location_embed_enc"):
        mod = getattr(encoder, nombre, None)
        if mod is None:
            continue
        original = mod.forward

        def forward(*args, _original=original, **kwargs):
            with torch.autocast(device_type="cuda", enabled=False):
                args = [a.float() if torch.is_tensor(a) else a for a in args]
                return _original(*args, **kwargs)

        mod.forward = forward


class SegGFMMeta(SegGFM):
    """SegGFM que recibe (N, 6 + 4, H, W): las 6 bandas y 4 canales constantes con
    [anio, dia_anio, lat, lon]. Pasa temporal_coords (N, 1, 2) y location_coords
    (N, 2) al encoder (TerraTorch los reenvía con **kwargs)."""

    def __init__(self, red, usar_tiempo=True, usar_ubicacion=True):
        super().__init__(red)
        self.usar_tiempo = usar_tiempo
        self.usar_ubicacion = usar_ubicacion

    def forward(self, x):
        img, meta = x[:, :-N_META], x[:, -N_META:, 0, 0].float()
        kwargs = {}
        if self.usar_tiempo:
            kwargs["temporal_coords"] = meta[:, None, 0:2]          # (N, T=1, 2)
        if self.usar_ubicacion:
            kwargs["location_coords"] = meta[:, 2:4]                 # (N, 2)
        salida = self.red(img, **kwargs).output
        if salida.dim() == 3:
            salida = salida.unsqueeze(1)
        return salida


def leer_metadatos(ruta, orden_ubicacion="latlon"):
    """{nombre.tif: float32[anio, dia_anio, c1, c2]} de metadatos_teselas.csv.
    orden_ubicacion="latlon" sigue la interfaz documentada del modelo (ficha de HF:
    "center latitude and longitude"; LocationEncoder lee [:, 0] como latitud). El
    script de inferencia oficial pasa rasterio.lnglat() = (lon, lat): por eso el
    orden es configurable ("lonlat") y queda registrado en cada corrida."""
    import pandas as pd
    if orden_ubicacion not in ("latlon", "lonlat"):
        raise ValueError(f"orden_ubicacion '{orden_ubicacion}': latlon | lonlat")
    d = pd.read_csv(ruta)
    faltan = {"nombre", "anio", "dia_anio", "lat", "lon"} - set(d.columns)
    if faltan:
        raise SystemExit(f"A {ruta} le faltan columnas: {sorted(faltan)}")
    c1, c2 = ("lat", "lon") if orden_ubicacion == "latlon" else ("lon", "lat")
    vals = d[["anio", "dia_anio", c1, c2]].to_numpy(dtype=np.float32)
    return {n if str(n).endswith(".tif") else f"{n}.tif": v for n, v in zip(d["nombre"], vals)}
