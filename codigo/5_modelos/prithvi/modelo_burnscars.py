"""
modelo_burnscars.py — Prithvi-EO-2.0-300M-BurnScars (IBM/NASA) para evaluación ZERO-SHOT:
el modelo ya ajustado para cicatrices de incendio en EE. UU., aplicado TAL CUAL a
nuestras teselas, sin entrenar nada.

Qué es: Prithvi-EO-2.0-300M (preentrenado) ajustado con el dataset HLS Burn Scars
(~800 recortes de 512 x 512 del territorio continental de EE. UU.). Su ficha reporta
IoU de test 87.52 en ESE dataset. Aquí se mide cuánto de eso se transfiere a Colombia
(cambio de dominio): no se usa como punto de partida de nada.

Configuración = la oficial (burn_scars_config.yaml y config.json del repo de HF
ibm-nasa-geospatial/Prithvi-EO-2.0-300M-BurnScars, verificados en nov. 2026):
  backbone  prithvi_eo_v2_300 (NO la variante TL), 6 bandas B02-B07, parche 16
  necks     SelectIndices [5,11,17,23] -> ReshapeTokensToImage -> LearnedInterpolateToPyramidal
  decoder   UNetDecoder, canales [512, 256, 128, 64]
  salida    2 clases con softmax (0 = no quemado, 1 = cicatriz)
  entrada   reflectancia 0-1 normalizada con media/desv. de SU dataset (abajo)
Pesos: Prithvi_EO_V2_300M_BurnScars.pt (checkpoint de Lightning; claves model.*).
Su pos_embed está guardado para 224 x 224 (197 posiciones): coincide con nuestras teselas.

Adaptación al protocolo (sin cambiar el modelo): la salida de 2 clases se convierte en
un solo logit z1 - z0. sigmoid(z1 - z0) = softmax(z)[1], así que la probabilidad de
quemado es exactamente la del modelo y prob >= 0.5 equivale a su argmax. Con eso se
mide con el mismo metrics.SegMetrics que los demás modelos.
"""

import torch
import torch.nn as nn

from modelo_prithvi import BANDAS_PRITHVI

HF_REPO = "ibm-nasa-geospatial/Prithvi-EO-2.0-300M-BurnScars"
HF_ARCHIVO = "Prithvi_EO_V2_300M_BurnScars.pt"

# media/desv. del dataset HLS Burn Scars (burn_scars_config.yaml), reflectancia 0-1
MEDIA_BURNSCARS = [0.033349706741586264, 0.05701185520536176, 0.05889748132001316,
                   0.2323245113436119, 0.1972854853760658, 0.11944914225186566]
DESV_BURNSCARS = [0.02269135568823774, 0.026807560223070237, 0.04004109844362779,
                  0.07791732423672691, 0.08708738838140137, 0.07241979477437814]


class BurnScarsBinario(nn.Module):
    """Envuelve el PixelWiseModel de 2 clases: entra (N, 6, H, W) normalizado y sale
    (N, 1, H, W) con el logit z1 - z0 (misma interfaz que los demás modelos)."""

    def __init__(self, red):
        super().__init__()
        self.red = red

    @property
    def encoder(self):
        return self.red.encoder

    def forward(self, x):
        z = self.red(x).output                     # (N, 2, H, W)
        return (z[:, 1] - z[:, 0]).unsqueeze(1)


def ruta_pesos(ruta=None):
    """Ruta local del checkpoint: la dada o la descarga de Hugging Face (1.3 GB, cacheada)."""
    if ruta:
        return ruta
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo_id=HF_REPO, filename=HF_ARCHIVO)


def estado_del_checkpoint(ck):
    """state_dict del checkpoint de Lightning sin el prefijo 'model.'."""
    sd = ck.get("state_dict", ck)
    return {k[len("model."):] if k.startswith("model.") else k: v for k, v in sd.items()}


def crear_burnscars(ruta=None):
    """Modelo BurnScars con sus pesos oficiales. Falla si sobra o falta cualquier peso."""
    from terratorch.models import EncoderDecoderFactory

    red = EncoderDecoderFactory().build_model(
        task="segmentation",
        backbone="prithvi_eo_v2_300",
        backbone_pretrained=False,             # todos los pesos salen del checkpoint
        backbone_bands=BANDAS_PRITHVI,
        necks=[{"name": "SelectIndices", "indices": [5, 11, 17, 23]},
               {"name": "ReshapeTokensToImage"},
               {"name": "LearnedInterpolateToPyramidal"}],
        decoder="UNetDecoder",
        decoder_channels=[512, 256, 128, 64],
        num_classes=2,
        rescale=True,
    )
    ck = torch.load(ruta_pesos(ruta), map_location="cpu", weights_only=True)
    sd = estado_del_checkpoint(ck)
    res = red.load_state_dict(sd, strict=False)
    if res.missing_keys or res.unexpected_keys:
        raise SystemExit(f"El checkpoint BurnScars no encaja con el modelo de TerraTorch: "
                         f"faltan {res.missing_keys[:5]}, sobran {res.unexpected_keys[:5]}")
    print(f"BurnScars: {len(sd)} tensores cargados (epoch {ck.get('epoch')} del ajuste original)")
    modelo = BurnScarsBinario(red)
    for p in modelo.parameters():
        p.requires_grad = False                # zero-shot: no se entrena nada
    return modelo


def normalizacion(norm, stats=None):
    """(media, desv) de 7 valores en el orden de las teselas (coastal primero, se descarta).
    norm="preentrenamiento": la del dataset HLS Burn Scars (la que espera el modelo);
    norm="dataset": stats.json."""
    if norm == "dataset":
        return list(stats["mean"]), list(stats["std"])
    if norm != "preentrenamiento":
        raise ValueError(f"norm '{norm}' no reconocida: preentrenamiento | dataset")
    return [stats["mean"][0]] + MEDIA_BURNSCARS, [stats["std"][0]] + DESV_BURNSCARS
