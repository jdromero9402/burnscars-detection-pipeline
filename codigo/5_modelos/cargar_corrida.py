"""
cargar_corrida.py — Reconstruye el modelo y el dataset de CUALQUIER corrida a partir
de su best.pt: los tradicionales (unet | deeplab | segformer, models.py) y los
modelos fundacionales (prithvi | clay, prithvi/train_gfm.py), y el modelo
BurnScars evaluado sin entrenar (burnscars, prithvi/zeroshot_burnscars.py).

Cada familia tiene su propia entrada: los tradicionales leen las 7 bandas
normalizadas con stats.json (BurnedAreaDataset); Prithvi y Clay leen 6 bandas con
la normalización de su preentrenamiento (DatasetGFM). El best.pt de los GFM trae
lo necesario para rehacerlo: model_name, backbone, norm y congelar. Con el encoder
congelado, best.pt no guarda el encoder: se reconstruye con los pesos preentrenados
(Prithvi se descarga de Hugging Face; Clay sale de --pesos-clay).

Lo usan predecir.py y analisis_tamano.py.
"""

import json
import sys
from pathlib import Path

import torch

_AQUI = Path(__file__).resolve().parent
# en local los GFM viven en prithvi/; en Colab todos los .py están juntos
if (_AQUI / "prithvi").is_dir() and str(_AQUI / "prithvi") not in sys.path:
    sys.path.insert(0, str(_AQUI / "prithvi"))

GFM = ("prithvi", "clay")
# "corrida" zero-shot de zeroshot_burnscars.py: su best.pt solo trae model_name y la ruta
# de los pesos oficiales (no hay pesos propios: el modelo no se entrena)
ZEROSHOT = ("burnscars",)
PESOS_CLAY_DEF = "/content/pesos/clay_v15_encoder.pt"


def leer_resumen(run_dir):
    rj = Path(run_dir) / "resumen.json"
    if not rj.exists():
        return {}
    with open(rj, encoding="utf-8") as f:
        return json.load(f)


def cargar_corrida(run_dir, data_root, split, device, pesos_clay=PESOS_CLAY_DEF):
    """(modelo en eval, dataset sin augmentación, ckpt, resumen) de una corrida."""
    run_dir = Path(run_dir)
    ckpt_path = run_dir / "best.pt"
    if not ckpt_path.exists():
        raise SystemExit(f"No existe {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    nombre = ckpt.get("model_name")
    if not nombre:
        raise SystemExit(f"{ckpt_path} no trae 'model_name'; no sé qué arquitectura crear.")
    resumen = leer_resumen(run_dir)

    if nombre in ZEROSHOT:
        from train_gfm import DatasetGFM
        import modelo_burnscars
        modelo = modelo_burnscars.crear_burnscars(ckpt.get("pesos"))
        ds = DatasetGFM(data_root, split, ckpt.get("norm", "preentrenamiento"), modelo=nombre)
    elif nombre in GFM:
        from train_gfm import DatasetGFM
        from modelo_prithvi import crear_prithvi, cargar_estado, leer_metadatos
        congelar = bool(ckpt.get("congelar", resumen.get("config", {}).get("congelar")))
        norm = ckpt.get("norm", "preentrenamiento")
        meta_cfg, meta = ckpt.get("metadatos"), None
        if nombre == "clay":
            import modelo_clay
            modelo = modelo_clay.crear_clay(pesos_clay, congelar=congelar)
        elif meta_cfg:
            # corrida de prithvi_metadatos.ipynb: mismas fechas/ubicaciones y mismo orden
            ruta = Path(meta_cfg["ruta"])
            if not ruta.exists():
                ruta = Path(data_root) / meta_cfg["csv"]
            meta = leer_metadatos(ruta, meta_cfg["orden_ubicacion"])
            modelo = crear_prithvi(ckpt.get("backbone", "prithvi_eo_v2_300_tl"),
                                   congelar=congelar, metadatos=True,
                                   usar_tiempo=meta_cfg["tiempo"],
                                   usar_ubicacion=meta_cfg["ubicacion"])
        else:
            modelo = crear_prithvi(ckpt.get("backbone", "prithvi_eo_v2_300_tl"),
                                   congelar=congelar)
        cargar_estado(modelo, ckpt["model_state"])
        ds = DatasetGFM(data_root, split, norm, modelo=nombre, metadatos=meta)
    else:
        from dataset import BurnedAreaDataset
        from models import crear_modelo
        modelo = crear_modelo(nombre)
        modelo.load_state_dict(ckpt["model_state"])
        ds = BurnedAreaDataset(data_root, split, augment=False)

    modelo = modelo.to(device).eval()
    return modelo, ds, ckpt, resumen


def contar_parametros(modelo):
    total = sum(p.numel() for p in modelo.parameters())
    entrenables = sum(p.numel() for p in modelo.parameters() if p.requires_grad)
    return total, entrenables
