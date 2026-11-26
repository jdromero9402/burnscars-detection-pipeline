#!/usr/bin/env python3
"""
Consolidación de hotspots FIRMS en eventos discretos de incendio mediante
ST-DBSCAN (clustering espacio-temporal con dos umbrales explícitos).

Dos detecciones pertenecen al mismo evento si están:
    - a menos de EPS_KM kilómetros   (cercanía espacial), Y
    - a menos de EPS_DIAS días        (cercanía temporal).

No se fuerza una equivalencia artificial entre km y días: se exige que se
cumplan AMBAS condiciones a la vez (vecindad espacio-temporal real).

Entrada (salida del paso 3, VIIRS y MODIS juntos; el clustering fusiona
detecciones del mismo incendio vistas por ambos sensores):
    datos/intermedios/firms/<departamento>/dentro_depto/{modis,viirs}.csv

Salida (en carpeta parametrizada por los parámetros y el departamento):
    datos/procesados/eventos/<EPS_KM>_<EPS_DIAS>_<MIN_SAMPLES>/<departamento>/
        - eventos.csv         -> un registro por evento (la tabla que alimenta dNBR)
        - hotspots_evento.csv -> los hotspots originales con su evento_id asignado

    Ejemplo: parámetros (2.0 3.0 1 valle) ->
        datos/procesados/eventos/2.0_3.0_1/valle/eventos.csv

Requisitos:
    pip install pandas numpy scikit-learn

Uso (desde cualquier carpeta; las rutas se anclan a la raíz del proyecto):
    python codigo/2_firms/4_agrupar_eventos.py                  # valores por defecto
    python codigo/2_firms/4_agrupar_eventos.py 2.0 3.0 1 valle  # eps_km eps_dias min_samples depto
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree


# =====================================================================
# Parámetros por defecto (ajustables por línea de comandos)
# =====================================================================
RAIZ = Path(__file__).resolve().parents[2]
DATOS = RAIZ / "datos"

EPS_KM = 5.0          # umbral espacial en kilómetros
EPS_DIAS = 3.0        # umbral temporal en días
MIN_SAMPLES = 3       # mínimo de detecciones para formar un evento
DEPARTAMENTO = "vichada"  # nombre del departamento (para la ruta de salida)

CARPETA_BASE = DATOS / "procesados/eventos"
RADIO_TIERRA_KM = 6371.0088

SENSORES = ("modis", "viirs")


def archivos_entrada(departamento):
    """Hotspots depurados y dentro del departamento (salida del paso 3).

    Se calcula a partir del departamento en vez de fijarse arriba, para que el
    override por línea de comandos cambie TAMBIÉN las entradas y no solo la
    carpeta de salida.
    """
    return [
        DATOS / f"intermedios/firms/{departamento}/dentro_depto/{sensor}.csv"
        for sensor in SENSORES
    ]



def col(cols, nombre):
    low = {c.lower(): c for c in cols}
    return low.get(nombre.lower())


def cargar_y_unir(archivos):
    """Carga los CSV, agrega columna 'sensor' desde 'instrument', y concatena."""
    dfs = []
    for ruta in archivos:
        # Detectar la columna de código y forzarla a texto (str) para que
        # pandas no la vuelva float (76001.0) ni pierda ceros iniciales (05001).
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
    """
    ST-DBSCAN con dos umbrales. Estrategia:
    1) BallTree con métrica haversine para vecinos espaciales dentro de eps_km.
    2) Entre esos vecinos, filtrar los que además cumplen |dt| <= eps_dias.
    3) Expandir clusters por densidad (lógica DBSCAN estándar) sobre esa
       definición de vecindad espacio-temporal.
    """
    n = len(df)
    lat_col = col(df.columns, "latitude") or col(df.columns, "lat")
    lon_col = col(df.columns, "longitude") or col(df.columns, "lon")
    fecha_col = col(df.columns, "acq_date")
    if not (lat_col and lon_col and fecha_col):
        raise ValueError("Faltan columnas latitude/longitude/acq_date")

    lat = df[lat_col].to_numpy(dtype=float)
    lon = df[lon_col].to_numpy(dtype=float)
    fecha = pd.to_datetime(df[fecha_col]).to_numpy()
    dias = (fecha - fecha.min()) / np.timedelta64(1, "D")  # días numéricos

    # BallTree haversine trabaja en radianes
    coords_rad = np.radians(np.column_stack([lat, lon]))
    tree = BallTree(coords_rad, metric="haversine")
    radio_rad = eps_km / RADIO_TIERRA_KM

    # Vecinos espaciales de cada punto
    vecinos_esp = tree.query_radius(coords_rad, r=radio_rad)

    # Construir vecindad espacio-temporal: intersección con umbral temporal
    def vecinos_st(i):
        cand = vecinos_esp[i]
        return cand[np.abs(dias[cand] - dias[i]) <= eps_dias]

    etiquetas = np.full(n, -1, dtype=int)  # -1 = ruido/no visitado
    visitado = np.zeros(n, dtype=bool)
    cluster_id = 0

    for i in range(n):
        if visitado[i]:
            continue
        visitado[i] = True
        vec = vecinos_st(i)
        if len(vec) < min_samples:
            etiquetas[i] = -1  # ruido (por ahora)
            continue
        # nuevo cluster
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

    # Con min_samples=1, los puntos aislados también son eventos propios
    if min_samples <= 1:
        sueltos = np.where(etiquetas == -1)[0]
        for j in sueltos:
            etiquetas[j] = cluster_id
            cluster_id += 1

    return etiquetas, lat_col, lon_col, fecha_col


def resumir_eventos(df, etiquetas, lat_col, lon_col, fecha_col):
    """Colapsa cada cluster en un registro de evento."""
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
            # código del municipio dominante (como texto, conserva ceros)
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


def main():
    global EPS_KM, EPS_DIAS, MIN_SAMPLES, DEPARTAMENTO
    # Permite override por línea de comandos: eps_km eps_dias min_samples departamento
    if len(sys.argv) >= 2:
        EPS_KM = float(sys.argv[1])
    if len(sys.argv) >= 3:
        EPS_DIAS = float(sys.argv[2])
    if len(sys.argv) >= 4:
        MIN_SAMPLES = int(sys.argv[3])
    if len(sys.argv) >= 5:
        DEPARTAMENTO = sys.argv[4]

    entradas = archivos_entrada(DEPARTAMENTO)
    faltantes = [str(p) for p in entradas if not p.exists()]
    if faltantes:
        print("ERROR: no encuentro los hotspots de entrada:")
        for f in faltantes:
            print(f"  {f}")
        print("Corre antes los pasos 1 a 3 para ese departamento.")
        sys.exit(1)

    # Carpeta de salida parametrizada:
    # datos/procesados/eventos/<EPS_KM>_<EPS_DIAS>_<MIN_SAMPLES>/<departamento>/
    subcarpeta = f"{EPS_KM}_{EPS_DIAS}_{MIN_SAMPLES}"
    carpeta_salida = CARPETA_BASE / subcarpeta / DEPARTAMENTO
    carpeta_salida.mkdir(parents=True, exist_ok=True)

    print(f"Parámetros: eps_km={EPS_KM}, eps_dias={EPS_DIAS}, "
          f"min_samples={MIN_SAMPLES}, departamento={DEPARTAMENTO}")
    print(f"Carpeta de salida: {carpeta_salida}")
    print("Cargando archivos...")
    df = cargar_y_unir(entradas)

    print("Ejecutando ST-DBSCAN...")
    etiquetas, lat_col, lon_col, fecha_col = st_dbscan(df, EPS_KM, EPS_DIAS, MIN_SAMPLES)
    n_eventos = len(set(etiquetas[etiquetas >= 0]))
    n_ruido = int((etiquetas == -1).sum())

    eventos, df_asignado = resumir_eventos(df, etiquetas, lat_col, lon_col, fecha_col)

    ruta_eventos = carpeta_salida / "eventos.csv"
    ruta_hotspots = carpeta_salida / "hotspots_evento.csv"
    eventos.to_csv(ruta_eventos, index=False)
    df_asignado.to_csv(ruta_hotspots, index=False)

    print(f"\nHotspots procesados: {len(df)}")
    print(f"Eventos identificados: {n_eventos}")
    if n_ruido:
        print(f"Hotspots como ruido (descartados): {n_ruido}")
    print(f"Reducción: {len(df)} hotspots -> {len(eventos)} eventos")
    print(f"\nGuardado en: {carpeta_salida}")
    print(f"  - {ruta_eventos}")
    print(f"  - {ruta_hotspots}")
    print("\nPrimeros eventos:")
    print(eventos.head(10).to_string(index=False))


if __name__ == "__main__":
    main()