#!/usr/bin/env python3
"""
Depuración de archivos FIRMS (MODIS o VIIRS) para detección de incendios
forestales. Aplica los filtros discutidos:

  1. type == 0        -> solo fuego de vegetación (descarta volcán, estática, agua)
  2. confidence       -> categórica (VIIRS: l/n/h): descarta 'l'
                         numérica  (MODIS: 0-100):  umbral configurable (>= 30)

Procesa una LISTA de archivos y genera un 'depurado_{entrada}' por cada uno.
Cualquier columna adicional (municipio, CODIGO_MUNICIPIO, etc.) se conserva
intacta: la depuración solo filtra filas por 'type' y 'confidence'.

Detección de sensor: por el CONTENIDO de la columna 'instrument' (SNPP, MODIS,
...), no por el nombre de columna, porque FIRMS a veces exporta VIIRS con
nombres genéricos (brightness/bright_t31).

Requisitos:
    pip install pandas

Uso:
    Rellena ARCHIVOS_ENTRADA abajo y corre:
        python codigo/2_firms/2_depurar_hotspots.py
    (Opcional) umbral MODIS distinto:
        python codigo/2_firms/2_depurar_hotspots.py 50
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
    DATOS / f"intermedios/firms/{depto}/con_municipio/{sensor}.csv"
    for depto in DEPARTAMENTOS
    for sensor in ("viirs", "modis")
]
# Cada salida va a la carpeta de esta etapa, junto a la de la etapa anterior:
#   intermedios/firms/<depto>/con_municipio/modis.csv -> .../depurado/modis.csv
CARPETA_ETAPA = "depurado"

UMBRAL_MODIS = 30   # confianza mínima para MODIS (numérica 0-100)


def col(cols, nombre):
    """Nombre real de una columna (case-insensitive)."""
    low = {c.lower(): c for c in cols}
    return low.get(nombre.lower())


def detectar_sensor_por_instrument(df):
    """Detecta el sensor leyendo el CONTENIDO de la columna 'instrument'."""
    inst_col = col(df.columns, "instrument")
    if not inst_col:
        return "DESCONOCIDO", None
    valores = df[inst_col].astype(str).str.upper().str.strip().unique()
    texto = " ".join(valores)
    viirs_marcas = ("SNPP", "S-NPP", "VIIRS", "N20", "NOAA-20", "NOAA20",
                    "J1", "JPSS", "N21", "NOAA-21")
    modis_marcas = ("MODIS", "TERRA", "AQUA")
    if any(m in texto for m in viirs_marcas):
        return "VIIRS", list(valores)
    if any(m in texto for m in modis_marcas):
        return "MODIS", list(valores)
    return "DESCONOCIDO", list(valores)


def confidence_es_categorica(serie):
    """True si los valores parecen l/n/h (categóricos), False si numéricos."""
    muestra = serie.dropna().astype(str).str.lower().str.strip().unique()
    categorias = {"l", "n", "h", "low", "nominal", "high"}
    coincidencias = sum(1 for v in muestra if v in categorias)
    return len(muestra) > 0 and coincidencias >= max(1, len(muestra) // 2)


def depurar(entrada_csv, salida_csv, umbral_modis=30):
    # Leer primero solo los encabezados para detectar la columna de código
    # y forzarla a texto (str), evitando que pandas la vuelva float (76001.0)
    encabezados = pd.read_csv(entrada_csv, nrows=0).columns
    cod_col = col(encabezados, "codigo_municipio")
    dtypes = {cod_col: str} if cod_col else None

    df = pd.read_csv(entrada_csv, dtype=dtypes)
    n0 = len(df)
    sensor, inst_valores = detectar_sensor_por_instrument(df)
    print(f"Archivo: {entrada_csv}")
    print(f"  Sensor detectado: {sensor}"
          + (f" (instrument={inst_valores})" if inst_valores else ""))
    print(f"  Filas iniciales: {n0}")

    # --- Filtro 1: type == 0 (fuego de vegetación) ---
    type_col = col(df.columns, "type")
    if type_col:
        antes = len(df)
        df = df[pd.to_numeric(df[type_col], errors="coerce") == 0]
        print(f"  Filtro type==0 (vegetacion): -{antes - len(df)} filas (quedan {len(df)})")
    else:
        print("  AVISO: no hay columna 'type'; me salto ese filtro.")

    # --- Filtro 2: confidence, decidido por el TIPO DE DATO real ---
    conf_col = col(df.columns, "confidence")
    if conf_col:
        antes = len(df)
        if confidence_es_categorica(df[conf_col]):
            norm = df[conf_col].astype(str).str.lower().str.strip()
            df = df[~norm.isin(["l", "low"])]
            print(f"  Filtro confidence categorica (descarta 'l'): "
                  f"-{antes - len(df)} filas (quedan {len(df)})")
        else:
            df = df[pd.to_numeric(df[conf_col], errors="coerce") >= umbral_modis]
            print(f"  Filtro confidence >= {umbral_modis} (numerica): "
                  f"-{antes - len(df)} filas (quedan {len(df)})")
    else:
        print("  AVISO: no hay columna 'confidence'; me salto ese filtro.")

    df.to_csv(salida_csv, index=False)
    if n0:
        print(f"  Guardado: {salida_csv} ({n0} -> {len(df)} filas, "
              f"{100*len(df)/n0:.1f}% conservado)\n")
    else:
        print(f"  Guardado: {salida_csv} (archivo de entrada vacio)\n")


def main():
    global UMBRAL_MODIS
    if len(sys.argv) > 1:
        UMBRAL_MODIS = int(sys.argv[1])

    if not ARCHIVOS_ENTRADA:
        print("ERROR: rellena la lista ARCHIVOS_ENTRADA en el script.")
        sys.exit(1)

    print(f"Umbral MODIS: {UMBRAL_MODIS}")
    print(f"Procesando {len(ARCHIVOS_ENTRADA)} archivo(s)...\n")
    for ruta in ARCHIVOS_ENTRADA:
        ruta = Path(ruta)
        salida = ruta.parents[1] / CARPETA_ETAPA / ruta.name
        salida.parent.mkdir(parents=True, exist_ok=True)
        depurar(ruta, salida, UMBRAL_MODIS)
    print("Listo.")


if __name__ == "__main__":
    main()