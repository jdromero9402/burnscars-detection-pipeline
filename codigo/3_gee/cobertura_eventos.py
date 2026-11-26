#!/usr/bin/env python3
"""
Cobertura del suelo de cada evento, para separar la quema de caña del resto en la
prueba de transferencia al Valle del Cauca.

Pregunta: en el Valle, los focos FIRMS se concentran en el cinturón cañero
(Candelaria, Palmira, El Cerrito...). La quema de caña es otro fenómeno que el fuego
de sabana de Vichada: la parcela se quema y se cosecha, y el dNBR mezcla las dos
cosas. Para no mezclar ese efecto con la transferencia, cada evento se marca como
"cultivo" u "otra" y los resultados se reportan por estrato.

Método (aproximado, se declara así):
- Se muestrea ESA WorldCover 2021 (v200, 10 m) en la posición de CADA hotspot del
  evento (hotspots_evento.csv). WorldCover no distingue la caña de otros cultivos:
  la clase 40 (cultivo) es el mejor proxy disponible. En el valle plano del Cauca
  casi todo el cultivo es caña.
- La posición de un hotspot tiene la incertidumbre del píxel FIRMS (375 m VIIRS,
  1 km MODIS); por eso se usa la proporción sobre todos los hotspots del evento y
  no un solo punto.
- estrato = "cultivo" si la mitad o más de sus hotspots caen en cultivo; si no, "otra".
- Se añade la elevación mediana (SRTM 30 m): el cinturón cañero es el fondo del
  valle (~950-1100 m); las laderas son otra cosa.

Salida: <eventos-dir>/cobertura_eventos.csv
    evento_id, n_hotspots, frac_cultivo, frac_arbol, frac_pasto, frac_arbusto,
    frac_otra, clase_mayoritaria, elev_mediana_m, estrato_cobertura

Uso:
    python codigo/3_gee/cobertura_eventos.py                       # Valle, >= 5 detecciones
    python codigo/3_gee/cobertura_eventos.py --eventos-dir datos/procesados/eventos/5.0_3.0_3/valle
"""

import argparse
from pathlib import Path

import ee
import pandas as pd

from exportar_dataset_dnbr import inicializar_ee

RAIZ = Path(__file__).resolve().parents[2]
EVENTOS_DIR = RAIZ / "datos/procesados/eventos/5.0_3.0_3/valle"
MIN_DETECCIONES = 5           # la misma regla con la que se exportó el Valle
UMBRAL_CULTIVO = 0.5

WORLDCOVER = "ESA/WorldCover/v200"
SRTM = "USGS/SRTMGL1_003"
CLASES = {10: "arbol", 20: "arbusto", 30: "pasto", 40: "cultivo", 50: "urbano",
          60: "suelo_desnudo", 80: "agua", 90: "humedal"}
LOTE = 4000                   # puntos por llamada a sampleRegions


def muestrear(puntos):
    """[(idx, lat, lon)] -> DataFrame idx, clase, elev."""
    img = (ee.ImageCollection(WORLDCOVER).first().select("Map").rename("clase")
           .addBands(ee.Image(SRTM).select("elevation").rename("elev")))
    filas = []
    for i in range(0, len(puntos), LOTE):
        feats = [ee.Feature(ee.Geometry.Point([lon, lat]), {"idx": int(k)})
                 for k, lat, lon in puntos[i:i + LOTE]]
        fc = img.sampleRegions(collection=ee.FeatureCollection(feats), scale=10,
                               geometries=False)
        info = fc.getInfo()["features"]
        filas += [f["properties"] for f in info]
        print(f"  muestreados {min(i + LOTE, len(puntos))}/{len(puntos)}")
    return pd.DataFrame(filas)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eventos-dir", default=str(EVENTOS_DIR))
    ap.add_argument("--min-detecciones", type=int, default=MIN_DETECCIONES)
    ap.add_argument("--proyecto", default=None,
                    help="proyecto de Google Cloud de Earth Engine (def: $EE_PROJECT)")
    args = ap.parse_args()

    carpeta = Path(args.eventos_dir)
    eventos = pd.read_csv(carpeta / "eventos.csv", dtype={"CODIGO_MUNICIPIO": str})
    hs = pd.read_csv(carpeta / "hotspots_evento.csv", dtype={"CODIGO_MUNICIPIO": str},
                     usecols=["latitude", "longitude", "evento_id"])
    ids = set(eventos.loc[eventos["n_detecciones"] >= args.min_detecciones, "evento_id"])
    hs = hs[hs["evento_id"].isin(ids)].reset_index(drop=True)
    print(f"{len(ids)} eventos con >= {args.min_detecciones} detecciones, {len(hs)} hotspots")

    inicializar_ee(args.proyecto)
    m = muestrear(list(zip(hs.index, hs["latitude"], hs["longitude"])))
    hs = hs.join(m.set_index("idx"))
    sin_dato = int(hs["clase"].isna().sum())
    if sin_dato:
        print(f"  [aviso] {sin_dato} hotspots sin dato de WorldCover (se omiten)")
    hs = hs.dropna(subset=["clase"])
    hs["clase"] = hs["clase"].astype(int).map(CLASES).fillna("otra")

    filas = []
    for eid, g in hs.groupby("evento_id"):
        frac = g["clase"].value_counts(normalize=True)
        f_cult = float(frac.get("cultivo", 0.0))
        principales = ("cultivo", "arbol", "pasto", "arbusto")
        filas.append({
            "evento_id": int(eid), "n_hotspots": len(g),
            "frac_cultivo": round(f_cult, 3),
            "frac_arbol": round(float(frac.get("arbol", 0.0)), 3),
            "frac_pasto": round(float(frac.get("pasto", 0.0)), 3),
            "frac_arbusto": round(float(frac.get("arbusto", 0.0)), 3),
            "frac_otra": round(float(frac.drop(list(principales), errors="ignore").sum()), 3),
            "clase_mayoritaria": frac.index[0],
            "elev_mediana_m": round(float(g["elev"].median()), 0),
            "estrato_cobertura": "cultivo" if f_cult >= UMBRAL_CULTIVO else "otra",
        })
    out = pd.DataFrame(filas).sort_values("evento_id")
    destino = carpeta / "cobertura_eventos.csv"
    out.to_csv(destino, index=False)

    print(f"\nGuardado: {destino}")
    print(out["estrato_cobertura"].value_counts().to_string())
    print("\nClase mayoritaria:")
    print(out["clase_mayoritaria"].value_counts().to_string())
    print("\nElevación mediana por estrato (m):")
    print(out.groupby("estrato_cobertura")["elev_mediana_m"].describe().round(0).to_string())


if __name__ == "__main__":
    main()
