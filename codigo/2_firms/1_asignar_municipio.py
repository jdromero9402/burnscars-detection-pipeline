#!/usr/bin/env python3
"""
Añade columnas 'municipio' y 'CODIGO_MUNICIPIO' a archivos FIRMS mediante
spatial join con los polígonos municipales del departamento señalado.

El código de municipio (DIVIPOLA) se obtiene, en orden de preferencia:
  1. De un campo de código en el propio shapefile (ADM2_PCODE, MPIO_CDPMP, ...)
     — lo más confiable, sale del mismo polígono que asignó el municipio.
  2. Si el shapefile no lo trae, cruzando por nombre con un CSV DIVIPOLA.

Procesa una LISTA de archivos FIRMS y genera un 'municipio_{entrada}' por cada uno.

Requisitos:
    pip install geopandas pandas

Uso:
        python codigo/2_firms/1_asignar_municipio.py           # DEPARTAMENTO del CONFIG (vichada)
        python codigo/2_firms/1_asignar_municipio.py valle     # otro departamento
"""

import os
import sys
import unicodedata
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point

# =====================================================================
# CONFIG: rellenar antes de correr
# =====================================================================
RAIZ = Path(__file__).resolve().parents[2]
DATOS = RAIZ / "datos"

DEPARTAMENTO = "vichada"

ARCHIVOS_FIRMS = [
    DATOS / f"crudos/firms/{DEPARTAMENTO}/modis.csv",
    DATOS / f"crudos/firms/{DEPARTAMENTO}/viirs.csv",
]
CARPETA_SALIDA = DATOS / f"intermedios/firms/{DEPARTAMENTO}/con_municipio"

SHAPEFILE_MUNICIPIOS = DATOS / "crudos/municipios_shapefile/col_admbnda_adm2_mgn_20200416.shp"
# CSV DIVIPOLA para el fallback por nombre (opcional si el shp ya trae código)
ARCHIVO_DIVIPOLA = DATOS / "crudos/divipola.csv"


def detectar_columna(cols, candidatas):
    low = {c.lower(): c for c in cols}
    for cand in candidatas:
        if cand in low:
            return low[cand]
    return None


def norm_texto(val):
    if pd.isna(val):
        return ""
    s = str(val).strip().lower()
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return s.replace("ñ", "n").replace("\ufffd", "")


def limpiar_codigo(val):
    """Normaliza un código DIVIPOLA a solo dígitos, conservando ceros (ej. CO76001 -> 76001)."""
    if pd.isna(val):
        return None
    s = str(val).strip().upper()
    if s.startswith("CO"):
        s = s[2:]
    s = "".join(c for c in s if c.isdigit())
    return s or None


def cargar_divipola(ruta):
    """dict {(depto_norm, muni_norm): codigo} para el fallback por nombre."""
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            df = pd.read_csv(ruta, encoding=enc, dtype=str)
            break
        except Exception:
            continue
    dep_c = detectar_columna(df.columns, ["nombre departamento", "departamento"])
    mun_c = detectar_columna(df.columns, ["nombre municipio", "municipio"])
    cod_c = detectar_columna(df.columns, ["código municipio", "codigo municipio", "codigo_municipio"])
    mapa = {}
    for _, r in df.iterrows():
        mapa[(norm_texto(r[dep_c]), norm_texto(r[mun_c]))] = limpiar_codigo(r[cod_c])
    return mapa


def preparar_municipios(shp_path, departamento, divipola_ruta):
    """Carga el shapefile, filtra el departamento, y prepara municipio + código."""
    muni = gpd.read_file(shp_path)
    dep_col = detectar_columna(muni.columns, ["name_1", "adm1_es", "adm1_name", "departamen"])
    mun_col = detectar_columna(muni.columns, ["name_2", "adm2_es", "adm2_name", "municipio", "mpio_cnmbr"])
    cod_col = detectar_columna(muni.columns, ["adm2_pcode", "mpio_cdpmp", "mpio_ccnct", "cod_mpio", "divipola"])
    if not mun_col:
        raise ValueError(f"No encuentro campo de municipio. Columnas: {list(muni.columns)}")

    if dep_col:
        muni = muni[muni[dep_col].str.contains(departamento, case=False, na=False)].copy()
        print(f"Municipios del departamento: {len(muni)} "
              f"(dep='{dep_col}', mun='{mun_col}', cod='{cod_col}')")

    # Determinar el código de cada municipio
    if cod_col:
        muni["CODIGO_MUNICIPIO"] = muni[cod_col].map(limpiar_codigo)
        print(f"Código tomado del shapefile (campo '{cod_col}')")
    else:
        # Fallback: cruzar por nombre con DIVIPOLA
        print("Shapefile sin campo de código; usando DIVIPOLA por nombre.")
        divipola = cargar_divipola(divipola_ruta)
        dep_norm = norm_texto(departamento)
        muni["CODIGO_MUNICIPIO"] = muni[mun_col].map(
            lambda m: divipola.get((dep_norm, norm_texto(m)), None))
        faltan = muni["CODIGO_MUNICIPIO"].isna().sum()
        if faltan:
            print(f"AVISO: {faltan} municipios del shp no cruzaron con DIVIPOLA por nombre:")
            print(muni.loc[muni["CODIGO_MUNICIPIO"].isna(), mun_col].tolist())

    muni = muni[[mun_col, "CODIGO_MUNICIPIO", "geometry"]].rename(columns={mun_col: "municipio"})
    if muni.crs is None:
        muni = muni.set_crs("EPSG:4326")
    else:
        muni = muni.to_crs("EPSG:4326")
    return muni


def procesar_archivo(firms_csv, muni, salida_csv):
    df = pd.read_csv(firms_csv)
    lat_col = detectar_columna(df.columns, ["latitude", "lat"])
    lon_col = detectar_columna(df.columns, ["longitude", "lon", "long"])
    if not lat_col or not lon_col:
        raise ValueError(f"{firms_csv}: no encuentro lat/lon. Columnas: {list(df.columns)}")

    geom = [Point(xy) for xy in zip(df[lon_col], df[lat_col])]
    pts = gpd.GeoDataFrame(df, geometry=geom, crs="EPSG:4326")

    joined = gpd.sjoin(pts, muni, how="left", predicate="within")
    joined = joined[~joined.index.duplicated(keep="first")]

    sin_muni = joined["municipio"].isna().sum()
    if sin_muni:
        print(f"  {os.path.basename(firms_csv)}: {sin_muni} puntos sin municipio "
              f"(fuera del departamento o sobre agua/borde), quedan como NaN.")

    out = pd.DataFrame(joined.drop(columns=["geometry", "index_right"], errors="ignore"))
    out.to_csv(salida_csv, index=False)
    print(f"  Guardado: {salida_csv} ({len(out)} filas)")


def main():
    global DEPARTAMENTO, ARCHIVOS_FIRMS, CARPETA_SALIDA
    if len(sys.argv) > 1:
        # el departamento del CLI cambia también las entradas y la salida
        DEPARTAMENTO = sys.argv[1]
        ARCHIVOS_FIRMS = [DATOS / f"crudos/firms/{DEPARTAMENTO}/{s}.csv"
                          for s in ("modis", "viirs")]
        CARPETA_SALIDA = DATOS / f"intermedios/firms/{DEPARTAMENTO}/con_municipio"
    if not ARCHIVOS_FIRMS:
        print("ERROR: rellena la lista ARCHIVOS_FIRMS en el script.")
        sys.exit(1)

    print("Preparando municipios...")
    muni = preparar_municipios(SHAPEFILE_MUNICIPIOS, DEPARTAMENTO, ARCHIVO_DIVIPOLA)

    print(f"\nProcesando {len(ARCHIVOS_FIRMS)} archivo(s) FIRMS...")
    CARPETA_SALIDA.mkdir(parents=True, exist_ok=True)
    for ruta in ARCHIVOS_FIRMS:
        # La etapa la indica la carpeta de salida, no un prefijo en el nombre:
        # crudos/firms/<depto>/modis.csv -> intermedios/firms/<depto>/con_municipio/modis.csv
        salida = CARPETA_SALIDA / Path(ruta).name
        procesar_archivo(ruta, muni, salida)

    print("\nListo.")


if __name__ == "__main__":
    main()