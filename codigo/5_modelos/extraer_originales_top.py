r"""
extraer_originales_top.py — Junta la imagen y la máscara originales de las
predicciones exportadas por predecir.py.

predecir.py escribe las N teselas mejor y peor segmentadas en top_predictions/
con nombres como

    mejor_01_evento_0123_1_2_sd0.874_iou0.812.tif
    peor_03_evento_0045_0_1_sd0.021_iou0.000.tif
    \______/ \_______________/ \___________________/
     rango       tesela         soft Dice e IoU

(también acepta el formato anterior, sin _sd: mejor_01_evento_0123_1_2_iou0.812.tif)

Este script lee esos nombres, busca la tesela (evento_0123_1_2.tif) en
dataset_teselado/<split>/images y masks, y la copia a dos carpetas nuevas dentro
de top_predictions:

    top_predictions/images/<rango>_<tesela>.tif
    top_predictions/masks/<rango>_<tesela>.tif

Se nombran con el mismo prefijo que la predicción para que en QGIS queden una
junto a la otra al ordenar por nombre.

Georreferenciación: si la tesela original no trae transform (las generadas antes
del cambio en teselar_dataset.py), se le pone el crs y el transform de su
predicción, que predecir.py sacó de inventario_teselas.csv. Así la imagen, la
máscara y la predicción caen en el mismo sitio en QGIS. Si la predicción tampoco
está georreferenciada, la tesela se copia tal cual.

Uso:
    python codigo/5_modelos/extraer_originales_top.py
    python codigo/5_modelos/extraer_originales_top.py --split val --top-dir <carpeta>
"""

import re
import shutil
import argparse
import warnings
from pathlib import Path

import rasterio
from rasterio.errors import NotGeoreferencedWarning

# las teselas antiguas no tienen transform y rasterio avisa en cada apertura
warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)

RAIZ = Path(__file__).resolve().parents[2]
TANDA = RAIZ / "datos/procesados/imagenes_eventos/event_images_30m_20_4km"

# rango (mejor_01 / peor_10), tesela (evento_0123_1_2), soft Dice opcional, IoU
PATRON = re.compile(r"^((?:mejor|peor)_\d+)_(.+_\d+_\d+)(?:_sd[^_]*)?_iou[^_]*\.tif$")


def partir_prediccion(nombre):
    """'mejor_01_evento_0123_1_2_sd0.874_iou0.812.tif' -> ('mejor_01', 'evento_0123_1_2')."""
    m = PATRON.match(nombre)
    return m.groups() if m else None


def georreferencia(path):
    """(crs, transform) del raster, o None si no está georreferenciado."""
    with rasterio.open(path) as src:
        if src.crs is None or src.transform.is_identity:
            return None
        return src.crs, src.transform


def copiar(origen, destino, geo):
    """Copia la tesela; si no tiene transform y hay `geo`, se lo pone."""
    if geo is None or georreferencia(origen) is not None:
        shutil.copy2(origen, destino)
        return False
    with rasterio.open(origen) as src:
        arr = src.read()
        perfil = {k: v for k, v in src.profile.items()
                  if k in {"driver", "dtype", "nodata"}}
    perfil.update(count=arr.shape[0], height=arr.shape[1], width=arr.shape[2],
                  crs=geo[0], transform=geo[1])
    with rasterio.open(destino, "w", **perfil) as dst:
        dst.write(arr)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--tanda", type=Path, default=TANDA,
                    help="carpeta con dataset_teselado/ y top_predictions/")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"],
                    help="split de dataset_teselado del que salieron las predicciones")
    ap.add_argument("--top-dir", type=Path, default=None,
                    help="carpeta de predicciones (def: <tanda>/top_predictions)")
    args = ap.parse_args()

    top_dir = args.top_dir or args.tanda / "predicciones_unet_G3"
    dir_split = args.tanda / "dataset_teselado" / args.split
    dir_img, dir_msk = dir_split / "images", dir_split / "masks"
    for d in (top_dir, dir_img, dir_msk):
        if not d.is_dir():
            raise SystemExit(f"No existe {d}")

    predicciones = sorted(p for p in top_dir.glob("*.tif") if p.is_file())
    if not predicciones:
        raise SystemExit(f"No hay .tif en {top_dir}")

    out_img, out_msk = top_dir / "images", top_dir / "masks"
    out_img.mkdir(exist_ok=True)
    out_msk.mkdir(exist_ok=True)
    print(f"{len(predicciones)} predicciones en {top_dir}")
    print(f"teselas de {dir_split}\n")

    hechos, georref, ignorados, faltan = 0, 0, [], []
    for p in predicciones:
        partes = partir_prediccion(p.name)
        if partes is None:
            ignorados.append(p.name)
            continue
        rango, tesela = partes
        img, msk = dir_img / f"{tesela}.tif", dir_msk / f"{tesela}.tif"
        if not (img.exists() and msk.exists()):
            faltan.append(f"{p.name} -> {tesela}.tif")
            continue

        geo = georreferencia(p)
        nombre = f"{rango}_{tesela}.tif"
        puso_geo = copiar(img, out_img / nombre, geo)
        copiar(msk, out_msk / nombre, geo)
        hechos += 1
        georref += puso_geo
        print(f"  {nombre:<36} <- {tesela}.tif"
              f"{'  (+ georreferencia de la predicción)' if puso_geo else ''}")

    print(f"\n{hechos} pares imagen/máscara escritos en {out_img} y {out_msk}")
    if georref:
        print(f"{georref} se georreferenciaron con el crs/transform de su predicción.")
    if ignorados:
        print(f"Ignorados ({len(ignorados)}, el nombre no es de predecir.py): "
              f"{', '.join(ignorados)}")
    if faltan:
        print(f"AVISO: {len(faltan)} sin tesela original en {dir_split}:")
        for s in faltan:
            print(f"  - {s}")


if __name__ == "__main__":
    main()
