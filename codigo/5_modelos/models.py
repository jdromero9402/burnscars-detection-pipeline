"""
models.py — Fábrica de los tres modelos tradicionales, todos desde cero.

Los tres salen de segmentation-models-pytorch (smp) con la MISMA llamada,
cambiando solo la arquitectura y el encoder. Esto garantiza que la comparación
sea justa: mismo framework, misma cabeza de segmentación, misma inicialización
aleatoria, misma cantidad de bandas de entrada.

Decisiones fijadas (ver docs/decisiones-tesis.md):
- in_channels=7  (todas las bandas HLS: coastal,blue,green,red,nir,swir1,swir2)
- encoder_weights=None  -> DESDE CERO (sin ImageNet), para que el contraste con
  Prithvi (fundacional, preentrenado) sea limpio: arquitectura vs preentrenamiento.
- classes=1  (segmentación binaria, se usa BCEWithLogits/Dice sobre 1 canal)

Backbones elegidos (equilibrio capacidad/VRAM para T4 16GB):
- U-Net       -> encoder resnet34
- DeepLabV3+  -> encoder resnet50
- SegFormer   -> encoder mit_b0   (transformer, arquitectónicamente cercano a Prithvi)
"""

import segmentation_models_pytorch as smp

N_BANDAS = 7
N_CLASES = 1

# arquitectura smp + encoder por cada nombre de modelo
CONFIG_MODELOS = {
    "unet":      {"arch": "Unet",         "encoder": "resnet34"},
    "deeplab":   {"arch": "DeepLabV3Plus", "encoder": "resnet50"},
    "segformer": {"arch": "Segformer",    "encoder": "mit_b0"},
}


def crear_modelo(nombre):
    nombre = nombre.lower()
    if nombre not in CONFIG_MODELOS:
        raise ValueError(f"Modelo '{nombre}' no reconocido. "
                         f"Opciones: {list(CONFIG_MODELOS)}")
    cfg = CONFIG_MODELOS[nombre]
    modelo = smp.create_model(
        arch=cfg["arch"],
        encoder_name=cfg["encoder"],
        encoder_weights=None,      # DESDE CERO
        in_channels=N_BANDAS,
        classes=N_CLASES,
    )
    return modelo


def contar_parametros(modelo):
    total = sum(p.numel() for p in modelo.parameters())
    entrenables = sum(p.numel() for p in modelo.parameters() if p.requires_grad)
    return total, entrenables
