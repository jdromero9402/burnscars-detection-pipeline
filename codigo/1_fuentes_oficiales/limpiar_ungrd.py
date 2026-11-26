#!/usr/bin/env python3
"""
Limpieza del archivo consolidado de UNGRD.

Deja un CSV nuevo con solo estas columnas:
    FECHA        (formato unificado YYYY-MM-DD, igual que IDEAM)
    DEPARTAMENTO (en minúsculas)
    MUNICIPIO    (en minúsculas)
    HECTAREAS    (numérica)

Correcciones:
  - Encoding Latin-1 (arregla tildes/ñ que se ven como �)
  - Unifica fechas mezcladas (3-ene-15 y 25/01/2021) a YYYY-MM-DD
  - Departamento y municipio a minúsculas

Requisitos:
    pip install pandas

Uso (desde cualquier carpeta; las rutas se anclan a la raiz del proyecto):
    python codigo/1_fuentes_oficiales/limpiar_ungrd.py
    python codigo/1_fuentes_oficiales/limpiar_ungrd.py entrada.csv salida.csv
"""

import sys
import unicodedata
from pathlib import Path

import pandas as pd

# =====================================================================
# CONFIG: rutas por defecto (se pueden sobreescribir por linea de comandos)
# =====================================================================
RAIZ = Path(__file__).resolve().parents[2]
DATOS = RAIZ / "datos"

ENTRADA = DATOS / "crudos/ungrd/consolidado_2015_2025.csv"
SALIDA = DATOS / "procesados/oficiales_limpios/ungrd.csv"

# Meses en español para el formato '3-ene-15'
MESES_ES = {
    "ene": 1, "feb": 2, "mar": 3, "abr": 4, "may": 5, "jun": 6,
    "jul": 7, "ago": 8, "sep": 9, "oct": 10, "nov": 11, "dic": 12,
}


def leer_csv_robusto(ruta):
    """Lee probando encodings y autodetectando separador (, o ;).

    Usa 'utf-8-sig' primero: es UTF-8 pero descarta el BOM (ï»¿) que Excel
    añade al exportar como 'CSV UTF-8'. Si no, ese BOM contamina el nombre
    de la primera columna (ej. 'ï»¿FECHA' en vez de 'FECHA').
    """
    with open(ruta, encoding="utf-8-sig", errors="replace") as fh:
        primera = fh.readline()
    sep = ";" if primera.count(";") > primera.count(",") else ","
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return pd.read_csv(ruta, encoding=enc, sep=sep)
        except Exception:
            continue
    return pd.read_csv(ruta, encoding="utf-8-sig", sep=sep,
                       engine="python", on_bad_lines="warn")


def norm_col(nombre):
    s = str(nombre)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.replace("\ufffd", "").replace("ñ", "n").replace("Ñ", "N")
    return s.strip().upper()


def buscar_columna(df, *candidatos):
    mapa = {norm_col(c): c for c in df.columns}
    for cand in candidatos:
        if cand in mapa:
            return mapa[cand]
    for cand in candidatos:
        for norm_nombre, real in mapa.items():
            if norm_nombre.startswith(cand):
                return real
    return None


def a_minusculas(serie):
    return (serie.astype(str)
                 .str.replace("\ufffd", "", regex=False)
                 .str.strip()
                 .str.lower())


def unificar_fecha(val):
    """
    Convierte a YYYY-MM-DD. Acepta dos formatos:
      - '3-ene-15'   (día-mesTexto-añoCorto)
      - '25/01/2021' (dd/mm/yyyy)
    """
    s = str(val).strip().lower()
    if not s or s in ("nan", "nat", ""):
        return None

    # Formato con mes en texto: 3-ene-15
    partes = s.split("-")
    if len(partes) == 3 and partes[1][:3] in MESES_ES:
        try:
            dia = int(partes[0])
            mes = MESES_ES[partes[1][:3]]
            anio = int(partes[2])
            anio += 2000 if anio < 100 else 0
            return pd.Timestamp(year=anio, month=mes, day=dia).date().isoformat()
        except Exception:
            return None

    # Formato ISO ya correcto (2021-01-25)
    if "-" in s and "/" not in s:
        f = pd.to_datetime(s, errors="coerce")
        return f.date().isoformat() if pd.notna(f) else None

    # Formato con barras dd/mm/yyyy
    f = pd.to_datetime(s, errors="coerce", dayfirst=True)
    return f.date().isoformat() if pd.notna(f) else None


def main(entrada, salida):
    df = leer_csv_robusto(entrada)
    print(f"Entrada: {entrada} ({len(df)} filas, {len(df.columns)} columnas)")

    col_fecha = buscar_columna(df, "FECHA")
    col_dep = buscar_columna(df, "DEPARTAMENTO")
    col_mun = buscar_columna(df, "MUNICIPIO")
    col_area = buscar_columna(df, "HECTAREAS", "AREA TOTAL", "AREATOTAL")
    col_cod = buscar_columna(df, "CODIGO MUNICIPIO", "CODIGO_MUNICIPIO", "COD MUNICIPIO")

    faltantes = [n for n, c in [("FECHA", col_fecha), ("DEPARTAMENTO", col_dep),
                                ("MUNICIPIO", col_mun), ("HECTAREAS", col_area)] if c is None]
    if faltantes:
        raise ValueError(f"No encuentro estas columnas: {faltantes}. "
                         f"Columnas disponibles: {list(df.columns)}")
    if col_cod is None:
        print("  AVISO: no encontré 'CODIGO MUNICIPIO'; la columna quedará vacía.")

    limpio = pd.DataFrame({
        "FECHA": df[col_fecha].map(unificar_fecha),
        "DEPARTAMENTO": a_minusculas(df[col_dep]),
        "MUNICIPIO": a_minusculas(df[col_mun]),
        "CODIGO_MUNICIPIO": (df[col_cod].astype(str).str.strip()
                             if col_cod else None),
        "HECTAREAS": pd.to_numeric(df[col_area], errors="coerce"),
    })

    antes = len(limpio)
    limpio = limpio[limpio["FECHA"].notna()]
    sin_fecha = antes - len(limpio)
    if sin_fecha:
        print(f"  Descartadas {sin_fecha} filas sin fecha válida")
    Path(salida).parent.mkdir(parents=True, exist_ok=True)
    limpio.to_csv(salida, index=False, encoding="utf-8")
    print(f"Guardado: {salida} ({len(limpio)} filas, encoding UTF-8)")
    print("\nPrimeras filas:")
    print(limpio.head().to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main(ENTRADA, SALIDA)
    elif len(sys.argv) == 3:
        main(sys.argv[1], sys.argv[2])
    else:
        print("Uso: python limpiar_ungrd.py [entrada_ungrd.csv salida.csv]")
        print("Sin argumentos usa las rutas por defecto del CONFIG.")
        sys.exit(1)