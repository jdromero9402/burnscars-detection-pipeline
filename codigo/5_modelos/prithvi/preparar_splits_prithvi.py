"""
preparar_splits_prithvi.py — Valida las teselas existentes y escribe los splits
que consume TerraTorch para Prithvi-EO-2.0. NO vuelve a teselar.

Prithvi se entrena y evalúa sobre EXACTAMENTE las mismas teselas que los modelos
tradicionales (dataset_teselado/, producido por codigo/4_dataset/teselar_dataset.py),
para que la comparación sea justa: mismo split por zona, mismo test, mismos
píxeles. Este script solo:

1. Valida cada par imagen/máscara: 224x224, 7 bandas float32 sin NaN, máscara
   1 banda con valores en {0, 1}, y que imagen y máscara existan ambas.
2. Escribe splits/{train,val,test}.txt con el nombre de cada tesela SIN
   extensión, una por línea (formato de train_split/val_split/test_split del
   GenericNonGeoSegmentationDataModule de TerraTorch [gomes2025terratorch]).
   OJO: en el YAML hay que poner allow_substring_split_file: false, porque con
   el emparejado por substring "evento_2854_0_0" también casaría con
   "evento_12854_0_0" (hay evento_id de 4 y 5 dígitos).
3. Escribe teselas_prithvi.csv (una fila por tesela: split, evento_id, fila,
   columna, fracción quemada). Es la base de los subconjuntos few-shot por
   EVENTO (Paso 3) y sustituye a inventario_teselas.csv, que solo existe en el
   Drive.
4. Reporta por split: teselas, eventos, % de píxeles quemados e histograma de
   fracción quemada por tesela -> guía la elección de la pérdida (focal/dice).

Procedencia de las decisiones:
- [Szwarcman et al. 2026, szwarcman2026prithvi] Prithvi-EO-2.0 usa parches de
  16 px y se preentrenó a 224x224 sobre HLS a 30 m: las teselas de 224 entran
  sin redimensionar (224/16 = 14 parches por lado).
- [Kaushik et al. 2026, kaushik2026gfm] Teselas de tamaño fijo alimentando por
  igual a todos los modelos comparados.
- [Adaptación propia] Split por ZONA geográfica (rejilla 0.5°, semilla 42) en
  vez de aleatorio: evita fuga espacial entre eventos vecinos. Se reutiliza tal
  cual el split del benchmark tradicional.
- [Limitación documentada] Las máscaras no traen ignore_index: los píxeles con
  nube/nodata se imputaron (media de la tesela) y cuentan como "no quemado" en
  TODOS los modelos por igual.

Uso:
    python preparar_splits_prithvi.py                         # ruta local por defecto
    python preparar_splits_prithvi.py --data-root /content/dataset_teselado
"""

import csv
import argparse
from pathlib import Path

import numpy as np
import rasterio

# ----------------------------------------------------------------------------
# CONFIG (editar aquí)
# ----------------------------------------------------------------------------
RAIZ = Path(__file__).resolve().parents[3]
TANDA = RAIZ / "datos/procesados/imagenes_eventos/event_images_30m_20_4km"

CONFIG = {
    "DATA_ROOT": TANDA / "dataset_teselado",   # carpeta con train/val/test
    "TILE": 224,
    "N_BANDAS": 7,          # coastal, blue, green, red, nir, swir1, swir2
    # Bordes del histograma de fracción quemada por tesela: (0], (0,1%], (1,10%],
    # (10,50%], (50,100%]
    "BORDES_HIST": [0.0, 0.01, 0.10, 0.50, 1.0],
}

CONJUNTOS = ("train", "val", "test")
COLUMNAS = ["split", "nombre", "evento_id", "fila", "col",
            "px_quemados", "px_totales", "frac_quemado"]


# ----------------------------------------------------------------------------
# Utilidades
# ----------------------------------------------------------------------------

def partes_nombre(stem):
    """'evento_0123_1_2' -> (123, 1, 2). None si no sigue el patrón.
    Se parsea el número (no se rehace con f'{id:04d}') porque los evento_id de
    5 dígitos no llevan relleno."""
    try:
        _, eid, fila, col = stem.rsplit("_", 3)
        return int(eid), int(fila), int(col)
    except ValueError:
        return None


def etiqueta_hist(frac, bordes):
    if frac <= bordes[0]:
        return "0"
    for lo, hi in zip(bordes[:-1], bordes[1:]):
        if frac <= hi:
            return f"({lo:.0%},{hi:.0%}]"
    return f">{bordes[-1]:.0%}"


def validar_par(p_img, p_msk, cfg):
    """Devuelve (px_quemados, px_totales) o lanza ValueError con el motivo."""
    tile = cfg["TILE"]
    with rasterio.open(p_img) as src:
        if (src.height, src.width) != (tile, tile):
            raise ValueError(f"imagen {src.height}x{src.width}")
        if src.count != cfg["N_BANDAS"]:
            raise ValueError(f"imagen con {src.count} bandas")
        img = src.read()
    if np.isnan(img).any():
        raise ValueError("imagen con NaN")
    with rasterio.open(p_msk) as src:
        if (src.height, src.width) != (tile, tile):
            raise ValueError(f"máscara {src.height}x{src.width}")
        msk = src.read(1)
    valores = np.unique(msk)
    if not np.isin(valores, (0, 1)).all():
        raise ValueError(f"máscara con valores {valores.tolist()}")
    return int((msk == 1).sum()), int(msk.size)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=str(CONFIG["DATA_ROOT"]),
                    help="carpeta con train/val/test (def: tanda local de 30 m)")
    args = ap.parse_args()
    cfg = CONFIG
    root = Path(args.data_root)
    dir_splits = root / "splits"
    dir_splits.mkdir(exist_ok=True)

    filas, invalidas = [], []
    for conjunto in CONJUNTOS:
        dir_img, dir_msk = root / conjunto / "images", root / conjunto / "masks"
        # glob("*.tif") no recoge los .tif.aux.xml que deja QGIS/GDAL
        imgs = {p.name for p in dir_img.glob("*.tif")}
        msks = {p.name for p in dir_msk.glob("*.tif")}
        for nombre in sorted(imgs ^ msks):
            invalidas.append((conjunto, nombre, "sin pareja imagen/máscara"))

        validas = []
        for nombre in sorted(imgs & msks):
            stem = Path(nombre).stem
            partes = partes_nombre(stem)
            if partes is None:
                invalidas.append((conjunto, nombre, "nombre no parseable"))
                continue
            try:
                px_q, px_t = validar_par(dir_img / nombre, dir_msk / nombre, cfg)
            except ValueError as e:
                invalidas.append((conjunto, nombre, str(e)))
                continue
            eid, fila, col = partes
            filas.append({"split": conjunto, "nombre": stem, "evento_id": eid,
                          "fila": fila, "col": col, "px_quemados": px_q,
                          "px_totales": px_t, "frac_quemado": round(px_q / px_t, 6)})
            validas.append(stem)

        with open(dir_splits / f"{conjunto}.txt", "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(validas) + "\n")
        print(f"  {conjunto}: {len(validas)} teselas válidas -> splits/{conjunto}.txt")

    with open(root / "teselas_prithvi.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNAS)
        w.writeheader()
        w.writerows(filas)

    if invalidas:
        with open(root / "teselas_invalidas.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["split", "archivo", "motivo"])
            w.writerows(invalidas)

    # ---- reporte ----
    bordes = cfg["BORDES_HIST"]
    etiquetas = ["0"] + [f"({lo:.0%},{hi:.0%}]" for lo, hi in zip(bordes[:-1], bordes[1:])]
    print("\n" + "=" * 72)
    print("REPORTE DE TESELAS PARA PRITHVI")
    print("=" * 72)
    print(f"{'split':<7}{'teselas':>8}{'eventos':>8}{'%px_quem':>10}  "
          + "  ".join(f"{e:>10}" for e in etiquetas))
    for conjunto in CONJUNTOS + ("GLOBAL",):
        sub = [r for r in filas if conjunto == "GLOBAL" or r["split"] == conjunto]
        if not sub:
            continue
        eventos = {r["evento_id"] for r in sub}
        pq = sum(r["px_quemados"] for r in sub)
        pt = sum(r["px_totales"] for r in sub)
        hist = {e: 0 for e in etiquetas}
        for r in sub:
            hist[etiqueta_hist(r["frac_quemado"], bordes)] += 1
        print(f"{conjunto:<7}{len(sub):>8}{len(eventos):>8}{100 * pq / pt:>9.3f}%  "
              + "  ".join(f"{hist[e]:>10}" for e in etiquetas))
    print(f"\nTeselas inválidas/descartadas: {len(invalidas)}"
          + (" -> teselas_invalidas.csv" if invalidas else ""))

    pt_train = sum(r["px_totales"] for r in filas if r["split"] == "train")
    pq_train = sum(r["px_quemados"] for r in filas if r["split"] == "train")
    if pt_train:
        pct = 100 * pq_train / pt_train
        print(f"\nPérdida: {pct:.2f}% de píxeles quemados en train -> desbalance fuerte.")
        print("  Focal loss como base; dice si la clase quemada no despega en validación.")
    print(f"\nArchivos: splits/{{train,val,test}}.txt  |  teselas_prithvi.csv  en {root}")


if __name__ == "__main__":
    main()
