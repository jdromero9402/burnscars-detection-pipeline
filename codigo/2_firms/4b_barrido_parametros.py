#!/usr/bin/env python3
"""
Consolidación de hotspots FIRMS en eventos discretos de incendio mediante
ST-DBSCAN (clustering espacio-temporal con dos umbrales explícitos).

Dos detecciones pertenecen al mismo evento si están:
    - a menos de EPS_KM kilómetros   (cercanía espacial), Y
    - a menos de EPS_DIAS días        (cercanía temporal).

MODOS DE USO
------------
1) Modo normal (una sola combinación) — igual que 4_agrupar_eventos.py:
       python codigo/2_firms/4b_barrido_parametros.py
       python codigo/2_firms/4b_barrido_parametros.py 2.0 3.0 1 valle
   Genera eventos.csv y hotspots_evento.csv en
   datos/procesados/eventos/<eps_km>_<eps_dias>_<min_samples>/<depto>/

2) Modo BARRIDO (varias combinaciones + métricas):
       python codigo/2_firms/4b_barrido_parametros.py barrido
   Corre todas las combinaciones de COMBINACIONES (abajo) y, por cada una,
   calcula:
     - Métricas descriptivas de estabilidad (nº eventos, ruido, tamaños,
       duraciones, eventos unitarios, ...).
     - (Opcional) Validación externa contra IDEAM/UNGRD por CODIGO_MUNICIPIO+mes
       (concordancia), si se dan las rutas en ARCHIVO_IDEAM / ARCHIVO_UNGRD.
   Escribe una tabla comparativa: resultados/barrido/barrido_metricas.csv

Requisitos:
    pip install pandas numpy scikit-learn
"""

import os
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree


# =====================================================================
# Parámetros por defecto (modo normal)
# =====================================================================
RAIZ = Path(__file__).resolve().parents[2]
DATOS = RAIZ / "datos"
RESULTADOS = RAIZ / "resultados"

EPS_KM = 5.0
EPS_DIAS = 3.0
MIN_SAMPLES = 3
DEPARTAMENTO = "vichada"

CARPETA_BASE = DATOS / "procesados/eventos"
RADIO_TIERRA_KM = 6371.0088

# =====================================================================
# Archivos de entrada (hotspots depurados dentro del depto, paso 3)
# =====================================================================
SENSORES = ("modis", "viirs")


def archivos_entrada(departamento):
    return [
        DATOS / f"intermedios/firms/{departamento}/dentro_depto/{sensor}.csv"
        for sensor in SENSORES
    ]


# =====================================================================
# MODO BARRIDO: combinaciones a evaluar  (eps_km, eps_dias, min_samples)
# =====================================================================
COMBINACIONES = [
    (2.0, 3.0, 1),
    (2.0, 3.0, 3),
    (5.0, 3.0, 3),
    (5.0, 5.0, 3),
    (10.0, 5.0, 5),
]

# (Opcional) Validación externa. Deja en None para omitirla.
# Deben ser los archivos LIMPIOS con columnas FECHA, CODIGO_MUNICIPIO, ...
ARCHIVO_IDEAM = None   # p.ej. DATOS / "procesados/oficiales_limpios/ideam.csv"
ARCHIVO_UNGRD = None   # p.ej. DATOS / "procesados/oficiales_limpios/ungrd.csv"
DEPARTAMENTO_OBJETIVO = "vichada"   # nombre depto para filtrar en IDEAM/UNGRD


def col(cols, nombre):
    low = {c.lower(): c for c in cols}
    return low.get(nombre.lower())


def norm(texto):
    if pd.isna(texto):
        return ""
    s = str(texto).strip().lower()
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return s.replace("ñ", "n")


def norm_codigo(val):
    if pd.isna(val):
        return ""
    s = str(val).strip().upper()
    if s.startswith("CO"):
        s = s[2:]
    if s.endswith(".0"):
        s = s[:-2]
    return "".join(c for c in s if c.isdigit())


def cargar_y_unir(archivos):
    """Carga los CSV, agrega columna 'sensor' desde 'instrument', y concatena."""
    dfs = []
    for ruta in archivos:
        encabezados = pd.read_csv(ruta, nrows=0).columns
        cod_col = col(encabezados, "codigo_municipio")
        dtypes = {cod_col: str} if cod_col else None
        d = pd.read_csv(ruta, dtype=dtypes)
        inst_col = col(d.columns, "instrument")
        if inst_col:
            inst = d[inst_col].astype(str).str.upper().str.strip()
            d["sensor"] = np.where(
                inst.str.contains("SNPP|VIIRS|N20|NOAA-20|J1|JPSS|N21", regex=True),
                "VIIRS",
                np.where(inst.str.contains("MODIS|TERRA|AQUA", regex=True),
                         "MODIS", "OTRO")
            )
        else:
            d["sensor"] = "DESCONOCIDO"
        d["_archivo_origen"] = ruta
        dfs.append(d)
        print(f"  Cargado {ruta}: {len(d)} filas")
    union = pd.concat(dfs, ignore_index=True, sort=False)
    print(f"Total unido: {len(union)} hotspots")
    return union


def st_dbscan(df, eps_km, eps_dias, min_samples):
    n = len(df)
    lat_col = col(df.columns, "latitude") or col(df.columns, "lat")
    lon_col = col(df.columns, "longitude") or col(df.columns, "lon")
    fecha_col = col(df.columns, "acq_date")
    if not (lat_col and lon_col and fecha_col):
        raise ValueError("Faltan columnas latitude/longitude/acq_date")

    lat = df[lat_col].to_numpy(dtype=float)
    lon = df[lon_col].to_numpy(dtype=float)
    fecha = pd.to_datetime(df[fecha_col]).to_numpy()
    dias = (fecha - fecha.min()) / np.timedelta64(1, "D")

    coords_rad = np.radians(np.column_stack([lat, lon]))
    tree = BallTree(coords_rad, metric="haversine")
    radio_rad = eps_km / RADIO_TIERRA_KM
    vecinos_esp = tree.query_radius(coords_rad, r=radio_rad)

    def vecinos_st(i):
        cand = vecinos_esp[i]
        return cand[np.abs(dias[cand] - dias[i]) <= eps_dias]

    etiquetas = np.full(n, -1, dtype=int)
    visitado = np.zeros(n, dtype=bool)
    cluster_id = 0

    for i in range(n):
        if visitado[i]:
            continue
        visitado[i] = True
        vec = vecinos_st(i)
        if len(vec) < min_samples:
            etiquetas[i] = -1
            continue
        etiquetas[i] = cluster_id
        semillas = list(vec)
        k = 0
        while k < len(semillas):
            j = semillas[k]
            k += 1
            if not visitado[j]:
                visitado[j] = True
                vecj = vecinos_st(j)
                if len(vecj) >= min_samples:
                    for x in vecj:
                        if x not in semillas:
                            semillas.append(x)
            if etiquetas[j] == -1:
                etiquetas[j] = cluster_id
        cluster_id += 1

    if min_samples <= 1:
        sueltos = np.where(etiquetas == -1)[0]
        for j in sueltos:
            etiquetas[j] = cluster_id
            cluster_id += 1

    return etiquetas, lat_col, lon_col, fecha_col


def resumir_eventos(df, etiquetas, lat_col, lon_col, fecha_col):
    df = df.copy()
    df["evento_id"] = etiquetas
    validos = df[df["evento_id"] >= 0].copy()
    validos[fecha_col] = pd.to_datetime(validos[fecha_col])

    frp_col = col(df.columns, "frp")
    mun_col = col(df.columns, "municipio")
    cod_col = col(df.columns, "codigo_municipio")

    filas = []
    for eid, g in validos.groupby("evento_id"):
        reg = {
            "evento_id": int(eid),
            "fecha_inicio": g[fecha_col].min().date(),
            "fecha_fin": g[fecha_col].max().date(),
            "duracion_dias": int((g[fecha_col].max() - g[fecha_col].min()).days) + 1,
            "n_detecciones": len(g),
            "centroide_lat": round(g[lat_col].mean(), 6),
            "centroide_lon": round(g[lon_col].mean(), 6),
        }
        if mun_col:
            modo = g[mun_col].mode()
            reg["municipio"] = modo.iloc[0] if len(modo) else ""
            reg["n_municipios"] = g[mun_col].nunique()
        if cod_col:
            modo_cod = g[cod_col].astype(str).mode()
            reg["CODIGO_MUNICIPIO"] = modo_cod.iloc[0] if len(modo_cod) else ""
        if frp_col:
            reg["frp_max"] = round(pd.to_numeric(g[frp_col], errors="coerce").max(), 2)
            reg["frp_medio"] = round(pd.to_numeric(g[frp_col], errors="coerce").mean(), 2)
        if "sensor" in g.columns:
            reg["sensores"] = ",".join(sorted(g["sensor"].unique()))
        filas.append(reg)

    eventos = pd.DataFrame(filas).sort_values("fecha_inicio").reset_index(drop=True)
    return eventos, df


# =====================================================================
# MÉTRICAS
# =====================================================================
def metricas_descriptivas(eventos, n_hotspots, n_ruido):
    """Estadísticas de estabilidad interpretables para un resultado de clustering."""
    n_ev = len(eventos)
    tam = eventos["n_detecciones"] if n_ev else pd.Series(dtype=float)
    dur = eventos["duracion_dias"] if n_ev else pd.Series(dtype=float)
    m = {
        "n_eventos": n_ev,
        "n_hotspots": n_hotspots,
        "n_ruido": n_ruido,
        "pct_ruido": round(100 * n_ruido / n_hotspots, 2) if n_hotspots else 0,
        "eventos_unitarios": int((tam == 1).sum()) if n_ev else 0,
        "pct_eventos_unitarios": round(100 * (tam == 1).sum() / n_ev, 2) if n_ev else 0,
        "tam_medio": round(tam.mean(), 2) if n_ev else 0,
        "tam_mediano": int(tam.median()) if n_ev else 0,
        "tam_max": int(tam.max()) if n_ev else 0,
        "dur_media_dias": round(dur.mean(), 2) if n_ev else 0,
        "dur_mediana_dias": int(dur.median()) if n_ev else 0,
        "dur_max_dias": int(dur.max()) if n_ev else 0,
        "eventos_dur_mayor_10d": int((dur > 10).sum()) if n_ev else 0,
    }
    return m


def cargar_oficial_para_val(ruta, dep_objetivo):
    """Carga IDEAM o UNGRD limpio y devuelve set de claves (codigo, anio_mes)."""
    if ruta is None or not os.path.exists(ruta):
        return None
    encabezados = pd.read_csv(ruta, nrows=0, encoding="utf-8-sig").columns
    cod_c = col(encabezados, "codigo_municipio")
    dtypes = {cod_c: str} if cod_c else None
    df = pd.read_csv(ruta, encoding="utf-8-sig", dtype=dtypes)
    dep_c = col(df.columns, "departamento")
    fec_c = col(df.columns, "fecha")
    if dep_c:
        df = df[df[dep_c].map(norm) == norm(dep_objetivo)]
    fecha = pd.to_datetime(df[fec_c], errors="coerce")
    codigo = df[cod_c].map(norm_codigo)
    am = fecha.dt.to_period("M").astype(str)
    claves = set(zip(codigo[fecha.notna()], am[fecha.notna()]))
    claves.discard(("", ""))
    return {k for k in claves if k[0] != ""}


def validacion_externa(eventos, claves_ideam, claves_ungrd):
    """Concordancia de los eventos (codigo, mes) contra las claves oficiales."""
    if eventos.empty or "CODIGO_MUNICIPIO" not in eventos.columns:
        return {}
    ev = eventos.copy()
    ev["anio_mes"] = pd.to_datetime(ev["fecha_inicio"]).dt.to_period("M").astype(str)
    ev["codigo"] = ev["CODIGO_MUNICIPIO"].map(norm_codigo)
    claves_firms = set(zip(ev["codigo"], ev["anio_mes"]))
    claves_firms.discard(("", ""))
    claves_firms = {k for k in claves_firms if k[0] != ""}

    res = {}
    for nombre, oficial in [("ideam", claves_ideam), ("ungrd", claves_ungrd)]:
        if oficial is None:
            continue
        inter = claves_firms & oficial
        solo_f = claves_firms - oficial
        solo_o = oficial - claves_firms
        con_act = len(inter) + len(solo_f) + len(solo_o)
        res[f"concord_{nombre}_%"] = round(100 * len(inter) / con_act, 2) if con_act else 0
        res[f"ambos_{nombre}"] = len(inter)
        res[f"solo_firms_vs_{nombre}"] = len(solo_f)
        res[f"solo_{nombre}"] = len(solo_o)
    return res


# =====================================================================
# Ejecución normal (una combinación) — genera los CSV
# =====================================================================
def correr_una(df, eps_km, eps_dias, min_samples, departamento, guardar=True):
    etiquetas, lat_col, lon_col, fecha_col = st_dbscan(df, eps_km, eps_dias, min_samples)
    n_ruido = int((etiquetas == -1).sum())
    eventos, df_asignado = resumir_eventos(df, etiquetas, lat_col, lon_col, fecha_col)

    if guardar:
        subcarpeta = f"{eps_km}_{eps_dias}_{min_samples}"
        carpeta_salida = CARPETA_BASE / subcarpeta / departamento
        carpeta_salida.mkdir(parents=True, exist_ok=True)
        eventos.to_csv(carpeta_salida / "eventos.csv", index=False)
        df_asignado.to_csv(carpeta_salida / "hotspots_evento.csv", index=False)
        print(f"  Guardado en: {carpeta_salida}")
    return eventos, n_ruido


def modo_normal():
    global EPS_KM, EPS_DIAS, MIN_SAMPLES, DEPARTAMENTO
    if len(sys.argv) >= 2:
        EPS_KM = float(sys.argv[1])
    if len(sys.argv) >= 3:
        EPS_DIAS = float(sys.argv[2])
    if len(sys.argv) >= 4:
        MIN_SAMPLES = int(sys.argv[3])
    if len(sys.argv) >= 5:
        DEPARTAMENTO = sys.argv[4]

    print(f"Parámetros: eps_km={EPS_KM}, eps_dias={EPS_DIAS}, "
          f"min_samples={MIN_SAMPLES}, departamento={DEPARTAMENTO}")
    print("Cargando archivos...")
    df = cargar_y_unir(archivos_entrada(DEPARTAMENTO))
    print("Ejecutando ST-DBSCAN...")
    eventos, n_ruido = correr_una(df, EPS_KM, EPS_DIAS, MIN_SAMPLES, DEPARTAMENTO, guardar=True)

    print(f"\nHotspots procesados: {len(df)}")
    print(f"Eventos identificados: {len(eventos)}")
    if n_ruido:
        print(f"Hotspots como ruido (descartados): {n_ruido}")
    print(f"Reducción: {len(df)} hotspots -> {len(eventos)} eventos")
    print("\nPrimeros eventos:")
    print(eventos.head(10).to_string(index=False))


def modo_barrido():
    print("=== MODO BARRIDO ===")
    print("Cargando archivos una sola vez...")
    df = cargar_y_unir(archivos_entrada(DEPARTAMENTO))
    n_hotspots = len(df)

    # Cargar fuentes oficiales una vez (si se dieron)
    claves_ideam = cargar_oficial_para_val(ARCHIVO_IDEAM, DEPARTAMENTO_OBJETIVO)
    claves_ungrd = cargar_oficial_para_val(ARCHIVO_UNGRD, DEPARTAMENTO_OBJETIVO)
    if claves_ideam is not None:
        print(f"IDEAM: {len(claves_ideam)} claves (codigo,mes) para validación")
    if claves_ungrd is not None:
        print(f"UNGRD: {len(claves_ungrd)} claves (codigo,mes) para validación")

    filas = []
    for (eps_km, eps_dias, min_s) in COMBINACIONES:
        print(f"\n-> Combinación eps_km={eps_km}, eps_dias={eps_dias}, min_samples={min_s}")
        eventos, n_ruido = correr_una(df, eps_km, eps_dias, min_s, DEPARTAMENTO, guardar=True)
        fila = {"eps_km": eps_km, "eps_dias": eps_dias, "min_samples": min_s}
        fila.update(metricas_descriptivas(eventos, n_hotspots, n_ruido))
        fila.update(validacion_externa(eventos, claves_ideam, claves_ungrd))
        filas.append(fila)
        print(f"   eventos={fila['n_eventos']}, ruido={fila['n_ruido']}, "
              f"dur_max={fila['dur_max_dias']}d, unitarios={fila['pct_eventos_unitarios']}%")

    tabla = pd.DataFrame(filas)
    carpeta_barrido = RESULTADOS / "barrido"
    carpeta_barrido.mkdir(parents=True, exist_ok=True)
    ruta = carpeta_barrido / "barrido_metricas.csv"
    tabla.to_csv(ruta, index=False)
    print(f"\n=== Tabla comparativa guardada: {ruta} ===")
    print(tabla.to_string(index=False))


def main():
    if len(sys.argv) >= 2 and sys.argv[1].lower() == "barrido":
        modo_barrido()
    else:
        modo_normal()


if __name__ == "__main__":
    main()