"""
modelo_clay.py — Clay v1.5 (encoder congelado) + UperNet, con la misma interfaz
que modelo_prithvi.py: entra (N, 6, H, W) normalizado y sale (N, 1, H, W) de logits.

Por qué no se usa la fábrica de Clay de TerraTorch 1.1 (Clay1_5ModelFactory): su
envoltorio fija las longitudes de onda en cero y el GSD en 10 m, y devuelve el
ClayMAE de preentrenamiento (que enmascara el 75 % de los parches), no las
características de un encoder. Aquí se usa directamente el `Encoder` de v1.5 que
trae TerraTorch, sin enmascarar, y se le pasan los metadatos correctos.

Encoder [Clay v1.5, configs/config.yaml y claymodel/model.py::clay_mae_large]
  ViT-L: dim 1024, 24 bloques, 16 cabezas, dim_head 64, mlp x4, parche 8 px.
  Capa de entrada dinámica: genera los pesos del patch embedding a partir de la
  longitud de onda de cada banda (por eso acepta las bandas HLS tal cual).
  224 px / 8 = rejilla de 28 x 28 = 784 parches + token CLS.
  Pesos: Hugging Face made-with-clay/Clay, v1.5/clay-v1.5.ckpt (5.16 GB, incluye
  el decoder MAE y el profesor DINOv2). preparar_pesos() extrae solo el encoder
  (claves "model.encoder.*", como claymodel/finetune/segment/factory.py).
Metadatos
  bandas    las 6 de Prithvi (blue, green, red, nir08, swir16, swir22): misma
            entrada para los dos modelos fundacionales
  ondas     las de sentinel-2-l2a en configs/metadata.yaml de Clay (µm)
  norm.     media/desv. de sentinel-2-l2a de Clay ÷ 10000 (están en reflectancia
            x10000; las teselas, en reflectancia 0-1). Se usa S2 y no
            landsat-c2l2-sr porque la de Landsat está en números digitales de la
            Colección 2, no en reflectancia.
  gsd       30 m (la resolución real de las teselas HLS)
  tiempo y lat/lon   ceros, como el ejemplo oficial de segmentación de Clay y
            como Kaushik et al.; Prithvi tampoco recibe fecha ni ubicación.
Decoder (igual que Prithvi): SelectIndices [5,11,17,23] -> ReshapeTokensToImage
  -> LearnedInterpolateToPyramidal -> UperNet 256 -> cabeza [128,64], 1 clase.
  Con parche 8 la pirámide sale a 112/56/28/14 px (Prithvi, parche 16: 56/28/14/7).

Verificado contra el código de TerraTorch 1.1 (backbones/clay_v15) y del
repositorio oficial de Clay (configs/metadata.yaml, claymodel/model.py,
claymodel/finetune/segment/factory.py), octubre 2026.
"""

from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn as nn

from modelo_prithvi import SegGFM, INDICES_NECK

HF_REPO, HF_ARCHIVO = "made-with-clay/Clay", "v1.5/clay-v1.5.ckpt"
CONFIG_ENCODER = {"dim": 1024, "depth": 24, "heads": 16, "dim_head": 64, "mlp_ratio": 4.0,
                  "patch_size": 8}

# sentinel-2-l2a en configs/metadata.yaml de Clay, para las 6 bandas de Prithvi
ONDAS_UM = [0.493, 0.56, 0.665, 0.865, 1.61, 2.19]
MEDIA_CLAY = [0.1105, 0.1355, 0.1552, 0.2785, 0.2388, 0.1835]
DESV_CLAY = [0.1809, 0.1757, 0.1888, 0.1648, 0.1470, 0.1379]
GSD_M = 30.0


class ClayBackbone(nn.Module):
    """Encoder de Clay v1.5 que devuelve la salida de CADA bloque, [(B, 1+L, D)] x 24,
    como espera la fábrica de TerraTorch (atributo out_channels + lista de tensores).
    Sin enmascarado ni barajado: todos los parches, en orden."""

    def __init__(self, encoder, ondas=ONDAS_UM, gsd=GSD_M):
        super().__init__()
        self.encoder = encoder
        self.patch_size = encoder.patch_size          # la fábrica lo usa para rellenar
        self.out_channels = [encoder.dim] * len(encoder.transformer.layers)
        self.register_buffer("ondas", torch.tensor(ondas, dtype=torch.float32), persistent=False)
        self.register_buffer("gsd", torch.tensor(gsd, dtype=torch.float32), persistent=False)

    def congelado(self):
        return not any(p.requires_grad for p in self.parameters())

    def forward(self, x, **kwargs):
        # con el encoder congelado no hace falta grafo: ahorra la memoria de
        # 24 bloques x 785 tokens
        with torch.no_grad() if self.congelado() else nullcontext():
            enc = self.encoder
            B = x.shape[0]
            parches, _ = enc.to_patch_embed(x, self.ondas)                 # [B L D]
            ceros = torch.zeros(B, 4, device=x.device, dtype=parches.dtype)
            parches = enc.add_encodings(parches, ceros, ceros, self.gsd)  # pos + gsd + tiempo/lugar
            cls = enc.cls_token.expand(B, -1, -1).to(parches.dtype)
            h = torch.cat([cls, parches], dim=1)                          # [B 1+L D]
            salidas = []
            capas = enc.transformer.layers
            for i, (atencion, mlp) in enumerate(capas):
                h = atencion(h) + h
                h = mlp(h) + h
                # la norma final del Transformer solo se aplica a la última salida
                salidas.append(enc.transformer.norm(h) if i == len(capas) - 1 else h)
        return salidas


def _crear_encoder():
    from terratorch.models.backbones.clay_v15.model import Encoder
    c = CONFIG_ENCODER
    return Encoder(mask_ratio=0.0, patch_size=c["patch_size"], shuffle=False, dim=c["dim"],
                   depth=c["depth"], heads=c["heads"], dim_head=c["dim_head"],
                   mlp_ratio=c["mlp_ratio"])


def preparar_pesos(ruta):
    """Devuelve la ruta a un .pt con SOLO el encoder de Clay v1.5 (~1.2 GB).
    Si no existe, descarga el checkpoint completo (5.16 GB) de Hugging Face, extrae
    las claves model.encoder.* y lo guarda en `ruta` (p. ej. en el Drive, para no
    descargar 5 GB en cada sesión)."""
    ruta = Path(ruta)
    if ruta.exists():
        return ruta
    from huggingface_hub import hf_hub_download
    print(f"Descargando {HF_REPO}/{HF_ARCHIVO} (5.16 GB)...")
    ckpt_path = hf_hub_download(repo_id=HF_REPO, filename=HF_ARCHIVO)
    try:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True, mmap=True)
    except Exception:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd = ck.get("state_dict", ck)
    enc = {k[len("model.encoder."):]: v.clone() for k, v in sd.items()
           if k.startswith("model.encoder.")}
    if not enc:
        raise SystemExit("El checkpoint no trae claves model.encoder.*: ¿cambió el formato?")
    ruta.parent.mkdir(parents=True, exist_ok=True)
    torch.save(enc, ruta)
    print(f"Encoder de Clay ({len(enc)} tensores) guardado en {ruta}")
    del ck, sd
    return ruta


def cargar_encoder(ruta_pesos):
    """Encoder de v1.5 con los pesos preentrenados. Falla si falta algún peso."""
    encoder = _crear_encoder()
    sd = torch.load(preparar_pesos(ruta_pesos), map_location="cpu", weights_only=True)
    res = encoder.load_state_dict(sd, strict=False)
    if res.missing_keys:
        raise SystemExit(f"Faltan pesos del encoder de Clay: {res.missing_keys[:5]}...")
    if res.unexpected_keys:
        print(f"[aviso] claves del checkpoint sin usar: {res.unexpected_keys[:5]}")
    return encoder


def crear_clay(ruta_pesos, congelar=True):
    """Clay v1.5 + UperNet con salida binaria de 1 canal (mismo decoder que Prithvi)."""
    from terratorch.models import EncoderDecoderFactory

    backbone = ClayBackbone(cargar_encoder(ruta_pesos))
    red = EncoderDecoderFactory().build_model(
        task="segmentation",
        backbone=backbone,
        necks=[{"name": "SelectIndices", "indices": INDICES_NECK["prithvi_eo_v2_300_tl"]},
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
    modelo = SegGFM(red)
    if congelar:
        for p in modelo.encoder.parameters():
            p.requires_grad = False
    return modelo


def normalizacion(norm, stats=None):
    """(media, desv) de 7 valores en el orden de las teselas (coastal primero, que
    después se descarta). norm="preentrenamiento": la de Clay para Sentinel-2;
    norm="dataset": stats.json."""
    if norm == "dataset":
        return list(stats["mean"]), list(stats["std"])
    if norm != "preentrenamiento":
        raise ValueError(f"norm '{norm}' no reconocida: preentrenamiento | dataset")
    return [stats["mean"][0]] + MEDIA_CLAY, [stats["std"][0]] + DESV_CLAY
