#!/usr/bin/env python3
"""
Exporta a Drive la imagen PRE-evento de las teselas exportadas por predecir.py.

El dataset solo trae la imagen POST (exportar_dataset_dnbr.py), pero para revisar
por qué una tesela sale mal predicha sirve ver el antes: si la "quemadura" de la
etiqueta ya estaba en la PRE, o si la PRE tiene nubes o huecos, el problema es la
etiqueta dNBR y no el modelo.

Para cada predicción de top_predictions (por defecto solo las peor_*):
  - el evento y las fechas salen del nombre (evento_XXXX) y de eventos.csv;
  - la grilla sale del propio GeoTIFF de la predicción (crs + transform, que
    predecir.py tomó del inventario), así que la PRE exportada es de 224x224 y
    cae píxel a píxel sobre la predicción, la tesela y su máscara;
  - el composite es EXACTAMENTE el PRE del dNBR: mediana de HLS L30+S30 de los
    DIAS_PRE días antes de fecha_inicio, con la misma máscara de nubes
    (coleccion_hls de exportar_dataset_dnbr.py).

Salida en Drive (carpeta plana): <CARPETA_DRIVE>/<rango>_<tesela>.tif, con el
mismo prefijo que la predicción. Al terminar las tareas, baja esa carpeta y
cópiala como top_predictions/pre_images/.

Requisitos: earthengine-api, pandas, rasterio; earthengine authenticate (una vez).

Uso:
    python codigo/3_gee/exportar_pre_evento.py --dry-run     # lista sin lanzar
    python codigo/3_gee/exportar_pre_evento.py
    python codigo/3_gee/exportar_pre_evento.py --rangos mejor,peor
"""

import re
import argparse
from pathlib import Path

import ee
import pandas as pd
import rasterio

from exportar_dataset_dnbr import coleccion_hls, DIAS_PRE, ESCALA, inicializar_ee

RAIZ = Path(__file__).resolve().parents[2]
TANDA = RAIZ / "datos/procesados/imagenes_eventos/event_images_30m_20_4km"
TOP_DIR = TANDA / "predicciones_unet_G3"
# el mismo CSV_EVENTOS que usa teselar_dataset.py
CSV_EVENTOS = RAIZ / "datos/procesados/eventos/5.0_3.0_3/vichada/eventos.csv"
CARPETA_DRIVE = "pre_evento_peores"

# mismo patrón que predecir.py / extraer_originales_top.py
PATRON = re.compile(r"^((?:mejor|peor)_\d+)_(.+)_(\d+)_(\d+)(?:_sd[^_]*)?_iou[^_]*\.tif$")


def leer_predicciones(top_dir, rangos):
    """[(path, rango, evento, tesela)] de las predicciones de `top_dir`."""
    salida = []
    for p in sorted(Path(top_dir).glob("*.tif")):
        m = PATRON.match(p.name)
        if not m or m.group(1).split("_")[0] not in rangos:
            continue
        rango, evento, yi, xi = m.groups()
        salida.append((p, rango, evento, f"{evento}_{yi}_{xi}"))
    return salida


def grilla(path):
    """(crs, [a,b,c,d,e,f], [oeste, sur, este, norte]) del GeoTIFF."""
    with rasterio.open(path) as src:
        if src.crs is None or src.transform.is_identity:
            return None
        t = src.transform
        return src.crs.to_string(), [t.a, t.b, t.c, t.d, t.e, t.f], list(src.bounds)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--top-dir", type=Path, default=TOP_DIR)
    ap.add_argument("--eventos", type=Path, default=CSV_EVENTOS)
    ap.add_argument("--rangos", default="peor", help="mejor, peor o ambos (coma)")
    ap.add_argument("--carpeta-drive", default=CARPETA_DRIVE)
    ap.add_argument("--proyecto", default=None,
                    help="proyecto de Google Cloud de Earth Engine (def: $EE_PROJECT)")
    ap.add_argument("--dry-run", action="store_true",
                    help="consulta escenas y lista, sin lanzar tareas")
    args = ap.parse_args()

    rangos = {x.strip() for x in args.rangos.split(",") if x.strip()}
    preds = leer_predicciones(args.top_dir, rangos)
    if not preds:
        raise SystemExit(f"No hay predicciones {sorted(rangos)} en {args.top_dir}")

    ev = pd.read_csv(args.eventos, usecols=["evento_id", "fecha_inicio"])
    fechas = dict(zip(ev["evento_id"].astype(int), ev["fecha_inicio"].astype(str)))

    inicializar_ee(args.proyecto)
    print(f"{len(preds)} predicciones {sorted(rangos)} en {args.top_dir}")
    print(f"Composite PRE: mediana HLS de {DIAS_PRE} días antes de fecha_inicio\n")

    lanzadas, problemas = 0, []
    for path, rango, evento, tesela in preds:
        nombre = f"{rango}_{tesela}"
        g = grilla(path)
        if g is None:
            problemas.append(f"{nombre}: la predicción no está georreferenciada")
            continue
        eid = int(evento.split("_")[-1])
        if eid not in fechas:
            problemas.append(f"{nombre}: evento {eid} no está en {args.eventos.name}")
            continue
        crs, transform, (oeste, sur, este, norte) = g

        region = ee.Geometry.Rectangle([oeste, sur, este, norte], crs, False)
        f_ini = ee.Date(fechas[eid])
        col = coleccion_hls(region, f_ini.advance(-DIAS_PRE, "day"), f_ini)
        n_escenas = col.size().getInfo()
        if n_escenas == 0:
            problemas.append(f"{nombre}: 0 escenas HLS en los {DIAS_PRE} días previos")
            continue

        print(f"  {nombre:<32} inicio {fechas[eid]}  escenas PRE: {n_escenas}")
        if args.dry_run:
            continue
        ee.batch.Export.image.toDrive(
            image=col.median().toFloat(),
            description=f"pre_{nombre}",
            folder=args.carpeta_drive,
            fileNamePrefix=nombre,
            region=region, crs=crs, crsTransform=transform,
            maxPixels=int(1e9)).start()
        lanzadas += 1

    print()
    if args.dry_run:
        print("--dry-run: no se lanzó ninguna tarea.")
    else:
        print(f"{lanzadas} tareas lanzadas -> carpeta Drive '{args.carpeta_drive}' "
              f"({ESCALA} m, grilla de cada tesela).")
        print("Progreso: https://code.earthengine.google.com/tasks o earthengine task list")
        print(f"Al terminar, cópiala como {args.top_dir / 'pre_images'}")
    if problemas:
        print(f"AVISO: {len(problemas)} sin exportar:")
        for s in problemas:
            print(f"  - {s}")


if __name__ == "__main__":
    main()
