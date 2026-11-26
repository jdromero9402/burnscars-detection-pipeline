#!/usr/bin/env python3
"""
Limpieza del archivo consolidado de IDEAM + asignación de código DIVIPOLA.

Deja un CSV nuevo con estas columnas:
    FECHA             (renombrada desde 'DIA', formato unificado YYYY-MM-DD)
    DEPARTAMENTO      (en minúsculas)
    MUNICIPIO         (en minúsculas)
    CODIGO_MUNICIPIO  (asignado desde DIVIPOLA por depto + municipio)
    HECTAREAS         (renombrada desde 'AREA TOTAL')

Como IDEAM no trae el código de municipio, se cruza con el archivo DIVIPOLA
usando nombre de departamento + municipio normalizados (sin tildes, minúsculas).

Requisitos:
    pip install pandas

Uso (desde cualquier carpeta; las rutas se anclan a la raiz del proyecto):
    python codigo/1_fuentes_oficiales/limpiar_ideam.py
    python codigo/1_fuentes_oficiales/limpiar_ideam.py entrada.csv divipola.csv salida.csv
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

ENTRADA = DATOS / "crudos/ideam/consolidado_2015_2024.csv"
ARCHIVO_DIVIPOLA = DATOS / "crudos/divipola.csv"
SALIDA = DATOS / "procesados/oficiales_limpios/ideam.csv"


def leer_csv_robusto(ruta):
    """Lee probando UTF-8 primero (ahora los archivos vienen en UTF-8)."""
    with open(ruta, encoding="utf-8", errors="replace") as fh:
        primera = fh.readline()
    sep = ";" if primera.count(";") > primera.count(",") else ","
    for enc in ("utf-8", "latin-1", "cp1252"):
        try:
            return pd.read_csv(ruta, encoding=enc, sep=sep, dtype=str)
        except Exception:
            continue
    return pd.read_csv(ruta, encoding="utf-8", sep=sep, dtype=str,
                       engine="python", on_bad_lines="warn")


def norm_texto(val):
    """Normaliza para cruce: sin tildes/ñ, minúsculas, sin espacios extra."""
    if pd.isna(val):
        return ""
    s = str(val).strip().lower()
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return s.replace("ñ", "n").replace("\ufffd", "")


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
    """Convierte fechas mezcladas a YYYY-MM-DD (dd/mm/yyyy en formato con barras)."""
    s = str(val).strip()
    if not s or s.lower() in ("nan", "nat", ""):
        return None
    if "-" in s and "/" not in s:
        f = pd.to_datetime(s, errors="coerce")
    else:
        f = pd.to_datetime(s, errors="coerce", dayfirst=True)
    return f.date().isoformat() if pd.notna(f) else None


def cargar_divipola(ruta):
    """Devuelve un dict {(depto_norm, muni_norm): codigo_municipio}."""
    df = leer_csv_robusto(ruta)
    dep_c = buscar_columna(df, "NOMBRE DEPARTAMENTO", "DEPARTAMENTO")
    mun_c = buscar_columna(df, "NOMBRE MUNICIPIO", "MUNICIPIO")
    cod_c = buscar_columna(df, "CODIGO MUNICIPIO", "COD MUNICIPIO", "CODIGO_MUNICIPIO")
    if not (dep_c and mun_c and cod_c):
        raise ValueError(f"DIVIPOLA: no encuentro columnas necesarias. "
                         f"Disponibles: {list(df.columns)}")
    mapa = {}
    for _, r in df.iterrows():
        clave = (norm_texto(r[dep_c]), norm_texto(r[mun_c]))
        # el código va como texto para conservar ceros a la izquierda (05001)
        mapa[clave] = str(r[cod_c]).strip()
    print(f"DIVIPOLA: {len(mapa)} municipios cargados")
    return mapa


def main(entrada, divipola_ruta, salida):
    df = leer_csv_robusto(entrada)
    print(f"Entrada: {entrada} ({len(df)} filas, {len(df.columns)} columnas)")

    col_fecha = buscar_columna(df, "DIA", "FECHA")
    col_dep = buscar_columna(df, "DEPARTAMENTO")
    col_mun = buscar_columna(df, "MUNICIPIO")
    col_area = buscar_columna(df, "AREA TOTAL", "AREATOTAL", "HECTAREAS")
    faltantes = [n for n, c in [("DIA/FECHA", col_fecha), ("DEPARTAMENTO", col_dep),
                                ("MUNICIPIO", col_mun), ("AREA TOTAL", col_area)] if c is None]
    if faltantes:
        raise ValueError(f"No encuentro estas columnas: {faltantes}. "
                         f"Disponibles: {list(df.columns)}")

    divipola = cargar_divipola(divipola_ruta)

    dep_min = a_minusculas(df[col_dep])
    mun_min = a_minusculas(df[col_mun])

    # Cruce por (departamento, municipio) normalizados
    claves = [(norm_texto(d), norm_texto(m)) for d, m in zip(dep_min, mun_min)]
    codigos = [divipola.get(k, None) for k in claves]

    limpio = pd.DataFrame({
        "FECHA": df[col_fecha].map(unificar_fecha),
        "DEPARTAMENTO": dep_min.values,
        "MUNICIPIO": mun_min.values,
        "CODIGO_MUNICIPIO": codigos,
        "HECTAREAS": pd.to_numeric(df[col_area], errors="coerce").values,
    })

    antes = len(limpio)
    limpio = limpio[limpio["FECHA"].notna()]
    sin_fecha = antes - len(limpio)
    if sin_fecha:
        print(f"  Descartadas {sin_fecha} filas sin fecha válida")

    sin_codigo = limpio["CODIGO_MUNICIPIO"].isna().sum()
    if sin_codigo:
        print(f"  AVISO: {sin_codigo} filas sin código DIVIPOLA (municipio no cruzó)")
        no_cruzan = (limpio[limpio["CODIGO_MUNICIPIO"].isna()]
                     [["DEPARTAMENTO", "MUNICIPIO"]].drop_duplicates())
        print("  Municipios sin código (revisar nombres):")
        print(no_cruzan.to_string(index=False))

    Path(salida).parent.mkdir(parents=True, exist_ok=True)
    limpio.to_csv(salida, index=False, encoding="utf-8")
    print(f"\nGuardado: {salida} ({len(limpio)} filas, encoding UTF-8)")
    print("\nPrimeras filas:")
    print(limpio.head().to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main(ENTRADA, ARCHIVO_DIVIPOLA, SALIDA)
    elif len(sys.argv) == 4:
        main(sys.argv[1], sys.argv[2], sys.argv[3])
    else:
        print("Uso: python limpiar_ideam.py [entrada_ideam.csv divipola.csv salida.csv]")
        print("Sin argumentos usa las rutas por defecto del CONFIG.")
        sys.exit(1)