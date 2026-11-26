"""
inventario_teselas.py — Una fila por tesela: área quemada + georreferenciación.

El logging de teselar_dataset.py es por EVENTO (tiling_log.csv), así que no hay
forma de responder "¿cuántas teselas tienen menos de 10 ha quemadas?" ni de
ordenarlas por área. Este script construye ese inventario, que es lo que consume
balancear_dataset.py para elegir qué teselas entran al dataset balanceado.

De paso resuelve el otro vacío: las teselas se escriben SIN transform
(teselar_dataset.py:501 lo elimina a propósito), así que un .tif de tesela abierto
en QGIS cae en el origen con matriz identidad. El transform real es reconstruible
exactamente porque:
  - el nombre evento_XXXX_{yi}_{xi}.tif codifica la posición en la grilla,
  - stride == tile == 224 (sin solape), así que el offset en píxeles es
    (xi*224, yi*224),
  - recortar_multiplo() corta por abajo-derecha, o sea que el origen
    superior-izquierdo del evento padre sigue siendo el origen de la grilla.

Se ejecuta EN LOCAL: necesita los eventos padre de TANDA/images, que no se suben
a Colab (allá solo va dataset_teselado.zip). El CSV resultante (<2 MB) sí viaja
al Drive y es lo que lleva la georreferenciación al entorno de Colab.

Uso:
    python codigo/4_dataset/inventario_teselas.py
    python codigo/4_dataset/inventario_teselas.py --data-root <otro> --salida <csv>
"""

import csv
import argparse
import warnings
from pathlib import Path

import numpy as np
import rasterio
from rasterio.errors import NotGeoreferencedWarning
from rasterio.windows import Window, transform as ventana_transform

RAIZ = Path(__file__).resolve().parents[2]
DATOS = RAIZ / "datos"
TANDA = DATOS / "procesados/imagenes_eventos/event_images_30m_20_4km"

CONFIG = {
    "DATA_ROOT": TANDA / "dataset_teselado",   # carpeta con train/val/test
    "CARPETA_PADRES": [TANDA / "images", TANDA / "images_no_HA"],
    "SALIDA": TANDA / "dataset_teselado" / "inventario_teselas.csv",
    "TILE": 224,
    # Mismo umbral que usa el teselado (fracción de píxeles quemados). A 30 m una
    # tesela cubre 4515.8 ha, así que 0.00222 ~ 10 ha.
    "UMBRAL_QUEMADO": 0.00222,
    # Área por píxel según la ESCALA del export (30 m -> 900 m² = 0.09 ha). No se
    # deriva del transform porque el CRS es EPSG:4326 (grados) y haría falta
    # cálculo geodésico; la escala del export es el dato autoritativo.
    "HA_POR_PIXEL": 0.09,
}

COLUMNAS = ["split", "nombre", "evento", "yi", "xi",
            "px_quemados", "px_totales", "frac_quemado", "ha_quemadas",
            "es_quemada", "crs", "t_a", "t_b", "t_c", "t_d", "t_e", "t_f"]

# Las teselas no tienen transform y rasterio avisa en cada apertura; el aviso es
# justamente lo que este script viene a resolver, así que se silencia.
warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)


def partir_nombre(nombre):
    """'evento_0003_1_2.tif' -> ('evento_0003', 1, 2).

    El sufijo son los DOS últimos campos separados por '_' (teselar_dataset.py:463);
    el evento puede tener cualquier número de dígitos, así que se corta por la
    derecha y no se asume un ancho fijo.
    """
    tallo = Path(nombre).stem
    partes = tallo.rsplit("_", 2)
    if len(partes) != 3 or not (partes[1].isdigit() and partes[2].isdigit()):
        raise ValueError(f"Nombre de tesela inesperado: {nombre}")
    return partes[0], int(partes[1]), int(partes[2])


def buscar_padre(evento, carpetas, cache):
    """Ruta del GeoTIFF del evento completo; None si no está (p.ej. si solo se
    conserva el dataset teselado). Se cachea porque 9 teselas comparten padre."""
    if evento in cache:
        return cache[evento]
    ruta = None
    for c in carpetas:
        cand = Path(c) / f"{evento}.tif"
        if cand.exists():
            ruta = cand
            break
    cache[evento] = ruta
    return ruta


def geo_del_padre(ruta_padre, cache):
    """(crs, transform) del evento padre, cacheado."""
    if ruta_padre in cache:
        return cache[ruta_padre]
    with rasterio.open(ruta_padre) as src:
        geo = (src.crs, src.transform)
    cache[ruta_padre] = geo
    return geo


def inventariar(data_root, carpetas_padres, tile, umbral, ha_px):
    filas = []
    sin_padre = set()
    cache_ruta, cache_geo = {}, {}

    for split in ("train", "val", "test"):
        dir_msk = Path(data_root) / split / "masks"
        if not dir_msk.is_dir():
            print(f"  (no existe {dir_msk}, se salta)")
            continue
        tifs = sorted(dir_msk.glob("*.tif"))
        print(f"  {split}: {len(tifs)} teselas")

        for i, t in enumerate(tifs, 1):
            with rasterio.open(t) as src:
                msk = src.read(1)
            px_tot = int(msk.size)
            px_q = int((msk > 0).sum())
            frac = px_q / px_tot

            evento, yi, xi = partir_nombre(t.name)

            # transform de la tesela = ventana (xi*tile, yi*tile) sobre el padre
            crs = t_coef = None
            padre = buscar_padre(evento, carpetas_padres, cache_ruta)
            if padre is None:
                sin_padre.add(evento)
            else:
                crs_p, t_p = geo_del_padre(padre, cache_geo)
                win = Window(xi * tile, yi * tile, tile, tile)
                tt = ventana_transform(win, t_p)
                crs = crs_p.to_string() if crs_p else None
                t_coef = [tt.a, tt.b, tt.c, tt.d, tt.e, tt.f]

            filas.append({
                "split": split, "nombre": t.name, "evento": evento,
                "yi": yi, "xi": xi,
                "px_quemados": px_q, "px_totales": px_tot,
                "frac_quemado": f"{frac:.8f}",
                "ha_quemadas": f"{px_q * ha_px:.2f}",
                "es_quemada": int(frac >= umbral),
                "crs": crs or "",
                # .17g: ida y vuelta exacta de un float64. Con menos dígitos el
                # origen se desplaza ~5e-11 grados (medio micrómetro, inocuo,
                # pero no hay razón para perder precisión al serializar).
                **{f"t_{k}": (f"{v:.17g}" if t_coef else "")
                   for k, v in zip("abcdef", t_coef or [None] * 6)},
            })

            if i % 2000 == 0:
                print(f"    [{i}/{len(tifs)}]")

    return filas, sin_padre


def resumir(filas, umbral, ha_px):
    """Reproduce los conteos de tiling_reporte.csv para poder contrastarlos."""
    print("\nResumen (contrastar con tiling_reporte.csv):")
    print(f"  {'split':<8}{'teselas':>9}{'quemadas':>10}{'negativas':>11}"
          f"{'%quem':>8}{'%px quem':>10}")
    total = {"n": 0, "q": 0, "px_q": 0, "px_t": 0}
    for split in ("train", "val", "test"):
        f = [x for x in filas if x["split"] == split]
        if not f:
            continue
        n = len(f)
        q = sum(x["es_quemada"] for x in f)
        px_q = sum(x["px_quemados"] for x in f)
        px_t = sum(x["px_totales"] for x in f)
        total["n"] += n
        total["q"] += q
        total["px_q"] += px_q
        total["px_t"] += px_t
        print(f"  {split:<8}{n:>9}{q:>10}{n - q:>11}"
              f"{q / n * 100:>7.1f}%{px_q / px_t * 100:>9.3f}%")
    if total["n"]:
        print(f"  {'GLOBAL':<8}{total['n']:>9}{total['q']:>10}"
              f"{total['n'] - total['q']:>11}"
              f"{total['q'] / total['n'] * 100:>7.1f}%"
              f"{total['px_q'] / total['px_t'] * 100:>9.3f}%")

    # distribución por área: es lo que guía el corte del balanceo
    print(f"\nTeselas por área quemada (umbral de 'quemada' = "
          f"{umbral:.5f} ~ {umbral * 50176 * ha_px:.0f} ha):")
    hs = np.array([float(x["ha_quemadas"]) for x in filas if x["split"] == "train"])
    if hs.size:
        rangos = [("= 0 ha", 0, 0), ("0 - 1 ha", 0, 1), ("1 - 5 ha", 1, 5),
                  ("5 - 10 ha", 5, 10), ("10 - 80 ha", 10, 80), (">= 80 ha", 80, np.inf)]
        for nom, lo, hi in rangos:
            if lo == 0 and hi == 0:
                n = int((hs == 0).sum())
            elif lo == 0:
                n = int(((hs > 0) & (hs < hi)).sum())
            else:
                n = int(((hs >= lo) & (hs < hi)).sum())
            print(f"    train {nom:<12}{n:>6}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--data-root", default=str(CONFIG["DATA_ROOT"]))
    ap.add_argument("--padres", nargs="*", default=[str(p) for p in CONFIG["CARPETA_PADRES"]],
                    help="carpetas con los eventos completos (evento_XXXX.tif)")
    ap.add_argument("--salida", default=str(CONFIG["SALIDA"]))
    ap.add_argument("--tile", type=int, default=CONFIG["TILE"])
    ap.add_argument("--umbral-quemado", type=float, default=CONFIG["UMBRAL_QUEMADO"])
    ap.add_argument("--ha-por-pixel", type=float, default=CONFIG["HA_POR_PIXEL"])
    args = ap.parse_args()

    print(f"Inventariando {args.data_root} ...")
    filas, sin_padre = inventariar(
        args.data_root, [Path(p) for p in args.padres],
        args.tile, args.umbral_quemado, args.ha_por_pixel)

    if not filas:
        raise SystemExit("No se encontró ninguna tesela.")

    salida = Path(args.salida)
    salida.parent.mkdir(parents=True, exist_ok=True)
    with open(salida, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNAS)
        w.writeheader()
        w.writerows(filas)

    resumir(filas, args.umbral_quemado, args.ha_por_pixel)

    con_geo = sum(1 for x in filas if x["crs"])
    print(f"\n{len(filas)} teselas -> {salida}")
    print(f"Con georreferenciación reconstruida: {con_geo}/{len(filas)}")
    if sin_padre:
        muestra = sorted(sin_padre)[:5]
        print(f"AVISO: {len(sin_padre)} evento(s) sin GeoTIFF padre "
              f"(ej. {muestra}); esas teselas van sin crs/transform.")
        print("       Revisa --padres: sin el evento completo no hay transform que reconstruir.")


if __name__ == "__main__":
    main()
