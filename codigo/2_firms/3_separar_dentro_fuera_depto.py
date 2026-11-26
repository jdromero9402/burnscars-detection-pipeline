#!/usr/bin/env python3
"""
Separa archivos FIRMS ya enriquecidos (con columna 'municipio') en dos grupos:

  * dentro_depto_{entrada}  -> registros con municipio asignado (dentro del depto)
  * fuera_depto_{entrada}   -> registros sin municipio (fuera del depto / agua / borde)

El segundo sirve para confirmar en GEE/QGIS que esos puntos caen fuera del
departamento (esquinas del bounding box en departamentos vecinos o sobre agua).

Se ejecuta DESPUÉS de 1_asignar_municipio.py (los archivos ya deben tener 'municipio').
Procesa una LISTA de archivos y genera el par de salidas por cada uno.

Requisitos:
    pip install pandas

Uso:
    Rellena ARCHIVOS_ENTRADA abajo y corre:
        python codigo/2_firms/3_separar_dentro_fuera_depto.py
"""

import os
import sys
from pathlib import Path

import pandas as pd

# =====================================================================
# CONFIG: rellenar antes de correr
# =====================================================================
RAIZ = Path(__file__).resolve().parents[2]
DATOS = RAIZ / "datos"

DEPARTAMENTOS = ["valle", "vichada"]

ARCHIVOS_ENTRADA = [
    DATOS / f"intermedios/firms/{depto}/depurado/{sensor}.csv"
    for depto in DEPARTAMENTOS
    for sensor in ("modis", "viirs")
]
# Este paso parte en dos: cada mitad va a su propia carpeta de etapa.
#   .../depurado/modis.csv -> .../dentro_depto/modis.csv  y  .../fuera_depto/modis.csv
CARPETA_DENTRO = "dentro_depto"
CARPETA_FUERA = "fuera_depto"


def col(cols, nombre):
    """Nombre real de una columna (case-insensitive)."""
    low = {c.lower(): c for c in cols}
    return low.get(nombre.lower())


def separar(entrada_csv):
    # Detectar la columna de código y forzarla a texto (str) para que pandas
    # no la vuelva float (76001.0) ni pierda ceros iniciales (05001).
    encabezados = pd.read_csv(entrada_csv, nrows=0).columns
    cod_col = col(encabezados, "codigo_municipio")
    dtypes = {cod_col: str} if cod_col else None

    df = pd.read_csv(entrada_csv, dtype=dtypes)
    n0 = len(df)

    mun_col = col(df.columns, "municipio")
    if not mun_col:
        raise ValueError(
            f"{entrada_csv}: no tiene columna 'municipio'. "
            f"¿Corriste 1_asignar_municipio.py antes? Columnas: {list(df.columns)}"
        )

    # Un registro "tiene municipio" si no es NaN y no es cadena vacía/espacios
    valores = df[mun_col].astype(str).str.strip()
    tiene = df[mun_col].notna() & (valores != "") & (valores.str.lower() != "nan")

    con = df[tiene]
    sin = df[~tiene]

    entrada = Path(entrada_csv)
    salida_con = entrada.parents[1] / CARPETA_DENTRO / entrada.name
    salida_sin = entrada.parents[1] / CARPETA_FUERA / entrada.name
    salida_con.parent.mkdir(parents=True, exist_ok=True)
    salida_sin.parent.mkdir(parents=True, exist_ok=True)
    con.to_csv(salida_con, index=False)
    sin.to_csv(salida_sin, index=False)

    print(f"Entrada: {entrada_csv} ({n0} registros)")
    print(f"  Dentro del depto: {len(con)} -> {salida_con}")
    print(f"  Fuera del depto:  {len(sin)} -> {salida_sin}")
    if n0:
        print(f"  ({100*len(sin)/n0:.1f}% fuera del depto, "
              f"esperable por la geometria del bounding box)\n")


def main():
    if not ARCHIVOS_ENTRADA:
        print("ERROR: rellena la lista ARCHIVOS_ENTRADA en el script.")
        sys.exit(1)

    print(f"Procesando {len(ARCHIVOS_ENTRADA)} archivo(s)...\n")
    for ruta in ARCHIVOS_ENTRADA:
        separar(ruta)
    print("Listo.")


if __name__ == "__main__":
    main()