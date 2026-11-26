"""
inferir.py — Aplica un modelo entrenado a un GeoTIFF nuevo, sin máscara.

predecir.py evalúa sobre un split del dataset (necesita images/, masks/ y el
inventario). Este script sirve para imágenes que nunca pasaron por el teselado:
por ejemplo, una exportación POST de exportar_dataset_dnbr.py de otra fecha o de
otra región.

Entrada: GeoTIFF con las 7 bandas HLS en el orden de la exportación
    coastal, blue, green, red, nir, swir1, swir2   (reflectancia, float)
Salida: GeoTIFF float32 de 2 bandas, con el crs y el transform de la entrada
    1 prob     probabilidad de quemado (sigmoid del logit)
    2 binaria  prob >= umbral (por defecto, umbral_val de resumen.json)
Los píxeles con NaN en alguna banda de entrada salen como NaN (nodata).

Cómo lo hace, para reutilizar sin cambios el preprocesado de cada modelo:
1. Recorre la imagen en ventanas de 224 x 224 sin solape. El borde se rellena
   hasta el múltiplo de 224 y luego se recorta.
2. Imputa los NaN de cada ventana con la media de su banda en esa ventana, igual
   que teselar_dataset.py.
3. Escribe las ventanas como teselas en una carpeta temporal con la estructura del
   dataset (test/images, test/masks vacías y stats.json).
4. cargar_corrida.py reconstruye el modelo y su dataset (7 bandas con stats.json
   para U-Net/DeepLab/SegFormer, 6 bandas con la normalización de
   preentrenamiento para Prithvi/Clay).

stats.json: el del train de Vichada, que viene con los pesos. Por defecto se busca
en --run-dir y en las dos carpetas de arriba.

Uso:
    python codigo/5_modelos/inferir.py --run-dir pesos/unet/G3 \\
        --imagen evento_0542.tif --salida pred_unet.tif
    python codigo/5_modelos/inferir.py --run-dir pesos/clay/CONG_6e-4 \\
        --imagen escena.tif --salida pred_clay.tif --pesos-clay clay_v15_encoder.pt
"""

import argparse
import json
import shutil
import tempfile
import warnings
from pathlib import Path

import numpy as np
import rasterio
import torch
from torch.utils.data import DataLoader

from cargar_corrida import cargar_corrida, PESOS_CLAY_DEF

# las teselas temporales van sin crs/transform, como las del teselado
warnings.filterwarnings("ignore", category=rasterio.errors.NotGeoreferencedWarning)

TILE = 224
N_BANDAS = 7


def buscar_stats(run_dir):
    run_dir = Path(run_dir).resolve()
    for d in (run_dir, run_dir.parent, run_dir.parent.parent):
        if (d / "stats.json").exists():
            return d / "stats.json"
    raise SystemExit(f"No encontré stats.json en {run_dir} ni en sus dos carpetas de "
                     f"arriba. Pásalo con --stats.")


def imputar_nan(ventana):
    """NaN -> media de la banda en la ventana (0 si la banda entera es NaN)."""
    ventana = ventana.copy()
    for b in range(ventana.shape[0]):
        banda = ventana[b]
        hueco = np.isnan(banda)
        if hueco.any():
            media = np.nanmean(banda) if not hueco.all() else 0.0
            banda[hueco] = media
    return ventana


def escribir_teselas(img, destino):
    """Parte (C,H,W) en ventanas de TILE y las escribe en destino/test/{images,masks}.
    Devuelve [(nombre, fila, col)]."""
    c, h, w = img.shape
    hp, wp = -(-h // TILE) * TILE, -(-w // TILE) * TILE
    relleno = np.full((c, hp, wp), np.nan, dtype=np.float32)
    relleno[:, :h, :w] = img
    d_img = destino / "test" / "images"
    d_msk = destino / "test" / "masks"
    d_img.mkdir(parents=True)
    d_msk.mkdir(parents=True)
    perfil = dict(driver="GTiff", height=TILE, width=TILE, dtype="float32")
    vacia = np.zeros((1, TILE, TILE), dtype=np.uint8)
    ventanas = []
    for fi in range(0, hp, TILE):
        for co in range(0, wp, TILE):
            nombre = f"v_{fi:06d}_{co:06d}.tif"
            ventana = imputar_nan(relleno[:, fi:fi + TILE, co:co + TILE])
            with rasterio.open(d_img / nombre, "w", count=c, **perfil) as dst:
                dst.write(ventana)
            with rasterio.open(d_msk / nombre, "w", count=1,
                               **{**perfil, "dtype": "uint8"}) as dst:
                dst.write(vacia)
            ventanas.append((nombre, fi, co))
    return ventanas, (hp, wp)


@torch.no_grad()
def predecir(modelo, ds, device, batch_size):
    """{nombre: prob (TILE,TILE)} en el orden de ds.nombres."""
    salida = {}
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    i = 0
    for img, _ in loader:
        prob = torch.sigmoid(modelo(img.to(device)).float()).cpu().numpy()[:, 0]
        for p in prob:
            salida[ds.nombres[i]] = p
            i += 1
    return salida


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, help="carpeta con best.pt y resumen.json")
    ap.add_argument("--imagen", required=True, help="GeoTIFF de 7 bandas HLS")
    ap.add_argument("--salida", required=True, help="GeoTIFF de salida (prob, binaria)")
    ap.add_argument("--stats", default=None, help="stats.json del train (def: se busca)")
    ap.add_argument("--umbral", type=float, default=None,
                    help="def: umbral_val de resumen.json (calibrado en val)")
    ap.add_argument("--pesos-clay", default=PESOS_CLAY_DEF,
                    help="encoder de Clay v1.5 (solo para las corridas de Clay)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--cpu", action="store_true", help="forzar CPU aunque haya GPU")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    stats = Path(args.stats) if args.stats else buscar_stats(args.run_dir)

    with rasterio.open(args.imagen) as src:
        img = src.read().astype(np.float32)
        perfil = src.profile
    if img.shape[0] != N_BANDAS:
        raise SystemExit(f"{args.imagen} tiene {img.shape[0]} bandas; se esperan "
                         f"{N_BANDAS} (coastal, blue, green, red, nir, swir1, swir2).")
    _, h, w = img.shape
    invalido = np.isnan(img).any(axis=0)

    tmp = Path(tempfile.mkdtemp(prefix="inferir_"))
    try:
        ventanas, (hp, wp) = escribir_teselas(img, tmp)
        shutil.copy(stats, tmp / "stats.json")
        modelo, ds, ckpt, resumen = cargar_corrida(args.run_dir, tmp, "test", device,
                                                   pesos_clay=args.pesos_clay)
        umbral = args.umbral if args.umbral is not None else resumen.get("umbral_val", 0.5)
        print(f"Modelo: {ckpt.get('model_name')} | {len(ventanas)} ventanas de {TILE} | "
              f"umbral {umbral} | {device}")
        probs = predecir(modelo, ds, device, args.batch_size)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    prob = np.full((hp, wp), np.nan, dtype=np.float32)
    for nombre, fi, co in ventanas:
        prob[fi:fi + TILE, co:co + TILE] = probs[nombre]
    prob = prob[:h, :w]
    prob[invalido] = np.nan
    binaria = np.where(np.isnan(prob), np.nan, (prob >= umbral).astype(np.float32))

    perfil.update(count=2, dtype="float32", nodata=np.nan, compress="deflate")
    Path(args.salida).parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(args.salida, "w", **perfil) as dst:
        dst.write(prob, 1)
        dst.write(binaria.astype(np.float32), 2)
        dst.set_band_description(1, "prob")
        dst.set_band_description(2, "binaria")
    quemado = np.nansum(binaria) * 0.09     # píxel de 30 m = 0.09 ha
    print(f"Escrito {args.salida} | {int(np.nansum(binaria))} px quemados "
          f"(~{quemado:.1f} ha si el píxel es de 30 m)")


if __name__ == "__main__":
    main()
