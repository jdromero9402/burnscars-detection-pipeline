"""
stats.py — Calcula media y desviación estándar por banda sobre el set de TRAIN.

Se ejecuta una sola vez antes de entrenar. Las estadísticas se calculan SOLO con
train (nunca con val/test: usar val/test aquí sería fuga de información) y se
guardan en stats.json. El dataset las lee para normalizar por banda.

HLS es reflectancia escalada; normalizar por banda (z-score) ayuda a que los
tres modelos converjan de forma estable y comparable.

Uso:
    python stats.py --data-root /content/dataset_teselado
"""

import json
import argparse
from pathlib import Path

import numpy as np
import rasterio


def calcular_stats(dir_images, n_bandas=None):
    """Media y std por banda con el algoritmo de acumulación en dos pasos
    (Welford por lotes): sum y sum de cuadrados, para no cargar todo en RAM."""
    tifs = sorted(Path(dir_images).glob("*.tif"))
    if not tifs:
        raise SystemExit(f"No hay .tif en {dir_images}")

    suma = None
    suma_sq = None
    n_px = 0

    for i, t in enumerate(tifs, 1):
        with rasterio.open(t) as src:
            arr = src.read().astype(np.float64)  # (bandas, H, W)
        b = arr.shape[0]
        if suma is None:
            suma = np.zeros(b)
            suma_sq = np.zeros(b)
        arr2 = arr.reshape(b, -1)
        suma += arr2.sum(axis=1)
        suma_sq += (arr2 ** 2).sum(axis=1)
        n_px += arr2.shape[1]
        if i % 200 == 0 or i == len(tifs):
            print(f"  [{i}/{len(tifs)}] teselas procesadas")

    media = suma / n_px
    var = suma_sq / n_px - media ** 2
    var = np.clip(var, 1e-8, None)      # evita raíz de negativos por redondeo
    std = np.sqrt(var)
    return media.tolist(), std.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/content/dataset_teselado",
                    help="carpeta con train/val/test")
    ap.add_argument("--salida", default=None,
                    help="ruta del stats.json (def: <data-root>/stats.json)")
    args = ap.parse_args()

    dir_train_img = Path(args.data_root) / "train" / "images"
    print(f"Calculando stats por banda sobre {dir_train_img} ...")
    media, std = calcular_stats(dir_train_img)

    salida = Path(args.salida) if args.salida else Path(args.data_root) / "stats.json"
    with open(salida, "w", encoding="utf-8") as f:
        json.dump({"mean": media, "std": std, "n_bandas": len(media)}, f, indent=2)

    print("\nEstadísticas por banda (orden: coastal, blue, green, red, nir, swir1, swir2):")
    for i, (m, s) in enumerate(zip(media, std)):
        print(f"  banda {i}: media={m:.2f}  std={s:.2f}")
    print(f"\nGuardado en {salida}")


if __name__ == "__main__":
    main()
