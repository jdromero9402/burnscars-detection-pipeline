"""
metadatos_teselas.py — Fecha y ubicación de cada tesela, para pasarlas a Prithvi-EO-2.0 TL
(experimento de prithvi_metadatos.ipynb).

Prithvi TL se preentrenó con la fecha de adquisición (año, día del año) y la ubicación
(latitud y longitud del centro) de cada muestra. Este script arma esos valores para las
teselas del dataset:

- UBICACIÓN: centro de la tesela (píxel 112, 112) con su transform de
  inventario_teselas.csv. El CRS de las teselas es EPSG:4326, así que sale en grados
  directamente; si fuera otro, se convierte con rasterio.warp.
- FECHA: la imagen POST no es de una fecha: es la mediana de las escenas HLS entre
  fecha_fin + 1 y fecha_fin + DIAS_POST (exportar_dataset_dnbr.py). Se usa el CENTRO de
  esa ventana, fecha_fin + DIAS_POST/2 (20 días), como fecha representativa.
  Las fechas de los eventos salen de split_eventos.csv + eventos.csv, con la misma
  función que usó la franja (clasificar_fuga.fechas_eventos).

Corre EN LOCAL (las fechas de los eventos no se suben a Colab). Salida, junto al
inventario, que hay que subir al Drive:
    metadatos_teselas.csv   nombre, split, evento, lat, lon, fecha_fin, fecha_post,
                            anio, dia_anio

Uso:
    python codigo/4_dataset/metadatos_teselas.py
"""

import sys
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clasificar_fuga as cf                                      # noqa: E402

DATASET = cf.TANDA / "dataset_teselado"
TILE = 224
# Colombia continental, con margen: para detectar coordenadas absurdas
LIMITES = {"lat": (-5.0, 14.0), "lon": (-82.0, -66.0)}


def centros(inv, tile=TILE):
    """(lat, lon) del centro de cada tesela a partir de su transform (t_a..t_f)."""
    m = tile / 2
    x = inv["t_c"] + inv["t_a"] * m + inv["t_b"] * m
    y = inv["t_f"] + inv["t_d"] * m + inv["t_e"] * m
    lon, lat = x.to_numpy(float), y.to_numpy(float)
    for crs in inv["crs"].dropna().unique():
        if str(crs).upper() in ("EPSG:4326", "OGC:CRS84"):
            continue
        from rasterio.warp import transform
        sel = (inv["crs"] == crs).to_numpy()
        lon[sel], lat[sel] = transform(crs, "EPSG:4326", list(x[sel]), list(y[sel]))
    return lat, lon


def main():
    cfg = cf.CONFIG
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inventario", default=str(DATASET / "inventario_teselas.csv"))
    ap.add_argument("--split-eventos", default=str(cfg["SPLIT_EVENTOS"]))
    ap.add_argument("--csv-eventos", default=str(cfg["CSV_EVENTOS"]))
    ap.add_argument("--dias-centro", type=int, default=cfg["DIAS_POST"] // 2,
                    help=f"días después de fecha_fin para la fecha representativa "
                         f"(def: DIAS_POST/2 = {cfg['DIAS_POST'] // 2})")
    ap.add_argument("--salida", default=str(DATASET / "metadatos_teselas.csv"))
    args = ap.parse_args()

    inv = pd.read_csv(args.inventario)
    fechas = cf.fechas_eventos(args.split_eventos, args.csv_eventos)
    sin_fecha = sorted(set(inv["evento"]) - set(fechas))
    if sin_fecha:
        raise SystemExit(f"{len(sin_fecha)} eventos del inventario sin fecha "
                         f"(ej. {sin_fecha[:3]})")

    lat, lon = centros(inv)
    fecha_fin = pd.to_datetime([fechas[e][2] for e in inv["evento"]])
    fecha_post = fecha_fin + pd.Timedelta(days=args.dias_centro)
    out = pd.DataFrame({
        "nombre": inv["nombre"], "split": inv["split"], "evento": inv["evento"],
        "lat": np.round(lat, 6), "lon": np.round(lon, 6),
        "fecha_fin": fecha_fin.strftime("%Y-%m-%d"), "fecha_post": fecha_post.strftime("%Y-%m-%d"),
        "anio": fecha_post.year, "dia_anio": fecha_post.dayofyear,
    })

    for col, (lo, hi) in LIMITES.items():
        fuera = out[(out[col] < lo) | (out[col] > hi)]
        if len(fuera):
            raise SystemExit(f"{len(fuera)} teselas con {col} fuera de Colombia "
                             f"(ej. {fuera.iloc[0][['nombre', 'lat', 'lon']].to_dict()}): "
                             f"¿transform o CRS mal leídos?")

    out.to_csv(args.salida, index=False)
    print(f"{len(out)} teselas -> {args.salida}")
    print(out.groupby("split").agg(teselas=("nombre", "size"), eventos=("evento", "nunique"),
                                   anio_min=("anio", "min"), anio_max=("anio", "max"),
                                   lat_min=("lat", "min"), lat_max=("lat", "max"),
                                   lon_min=("lon", "min"), lon_max=("lon", "max")).to_string())
    print("\nSube metadatos_teselas.csv a la carpeta del Drive del benchmark.")


if __name__ == "__main__":
    main()
