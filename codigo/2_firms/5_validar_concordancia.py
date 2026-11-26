#!/usr/bin/env python3
"""
Comparación de concordancia entre eventos de incendio detectados por FIRMS
y los reportes oficiales de UNGRD e IDEAM, a nivel CÓDIGO DE MUNICIPIO + mes.

El cruce se hace por CODIGO_MUNICIPIO (DIVIPOLA), no por nombre: es más robusto
porque evita tildes, mayúsculas, variantes de escritura y nombres oficiales
distintos (p. ej. 'Guadalajara de Buga' vs 'Buga'). El nombre del municipio se
conserva solo para mostrarlo en la tabla de salida.

Genera en resultados/concordancia/:
  - concordancia_mensual.csv  -> tabla con conteos por fuente y categoría
  - serie_temporal.png        -> nº de eventos por mes, las tres fuentes
  - matriz_ungrd.png          -> matriz 2x2 concordancia FIRMS vs UNGRD
  - matriz_ideam.png          -> matriz 2x2 concordancia FIRMS vs IDEAM
  - matriz_ambos.png          -> matriz 2x2 concordancia FIRMS vs (UNGRD o IDEAM)

Requisitos:
    pip install pandas numpy matplotlib

Uso (desde cualquier carpeta):
    1. Ajusta DEPARTAMENTO_OBJETIVO y PARAMS_CLUSTERING en CONFIG (abajo).
    2. python codigo/2_firms/5_validar_concordancia.py
"""

import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =====================================================================
# CONFIG: rellena las rutas antes de correr
# =====================================================================
RAIZ = Path(__file__).resolve().parents[2]
DATOS = RAIZ / "datos"
RESULTADOS = RAIZ / "resultados"

DEPARTAMENTO_OBJETIVO = "vichada"
PARAMS_CLUSTERING = "5.0_3.0_3"   # carpeta <eps_km>_<eps_dias>_<min_samples>

ARCHIVO_FIRMS = DATOS / f"procesados/eventos/{PARAMS_CLUSTERING}/{DEPARTAMENTO_OBJETIVO}/eventos.csv"
ARCHIVO_UNGRD = DATOS / "procesados/oficiales_limpios/ungrd.csv"
ARCHIVO_IDEAM = DATOS / "procesados/oficiales_limpios/ideam.csv"

CARPETA_SALIDA = RESULTADOS / "concordancia"
# Paleta de tu tesis
VERDE = "#2E5A3E"
NARANJA = "#D35400"
GRIS = "#7F8C8D"


def norm(texto):
    """Minúsculas y sin tildes/ñ, para comparar nombres de departamento."""
    if pd.isna(texto):
        return ""
    s = str(texto).strip().lower()
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return s.replace("ñ", "n")


def norm_codigo(val):
    """Normaliza un código DIVIPOLA a texto de solo dígitos (quita .0, CO, espacios)."""
    if pd.isna(val):
        return ""
    s = str(val).strip().upper()
    if s.startswith("CO"):
        s = s[2:]
    # quitar posible sufijo .0 de lecturas float previas
    if s.endswith(".0"):
        s = s[:-2]
    s = "".join(c for c in s if c.isdigit())
    return s


def col(cols, nombre):
    low = {c.lower(): c for c in cols}
    return low.get(nombre.lower())


def leer_csv(ruta):
    """Lee un CSV ya limpio (UTF-8). Usa utf-8-sig para descartar el BOM de
    Excel, y lee CODIGO_MUNICIPIO como texto (evita .0 y conserva ceros)."""
    encabezados = pd.read_csv(ruta, nrows=0, encoding="utf-8-sig").columns
    cod_c = col(encabezados, "codigo_municipio")
    dtypes = {cod_c: str} if cod_c else None
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return pd.read_csv(ruta, encoding=enc, dtype=dtypes)
        except Exception:
            continue
    with open(ruta, encoding="utf-8-sig", errors="replace") as fh:
        return pd.read_csv(fh, dtype=dtypes)


# ---------------------------------------------------------------------
# Cargadores -> devuelven DataFrame con [codigo, municipio, anio_mes]
# ---------------------------------------------------------------------
def cargar_firms(ruta):
    df = leer_csv(ruta)
    cod_col = col(df.columns, "codigo_municipio")
    mun_col = col(df.columns, "municipio")
    fecha_col = col(df.columns, "fecha_inicio") or col(df.columns, "acq_date")
    if not cod_col:
        raise ValueError(f"FIRMS: falta columna CODIGO_MUNICIPIO. Columnas: {list(df.columns)}")
    out = pd.DataFrame({
        "codigo": df[cod_col].map(norm_codigo),
        "municipio": df[mun_col].map(norm) if mun_col else "",
        "fecha": pd.to_datetime(df[fecha_col], errors="coerce"),
    })
    out["anio_mes"] = out["fecha"].dt.to_period("M").astype(str)
    out = out[out["codigo"] != ""]
    return out.dropna(subset=["fecha"])[["codigo", "municipio", "anio_mes"]]


def cargar_oficial(ruta, dep_objetivo, filtrar_incendio=False):
    """Carga UNGRD o IDEAM ya limpios: FECHA (ISO), DEPARTAMENTO, MUNICIPIO,
    CODIGO_MUNICIPIO, HECTAREAS. Cruza por código."""
    df = leer_csv(ruta)
    cod_c = col(df.columns, "codigo_municipio")
    mun_c = col(df.columns, "municipio")
    dep_c = col(df.columns, "departamento")
    fec_c = col(df.columns, "fecha")
    eve_c = col(df.columns, "evento")
    if not cod_c:
        raise ValueError(f"{ruta}: falta CODIGO_MUNICIPIO. Columnas: {list(df.columns)}")

    # Filtrar por departamento si la columna existe
    if dep_c:
        df = df[df[dep_c].map(norm) == norm(dep_objetivo)].copy()
    # Filtrar incendios si se pide y hay columna de evento (UNGRD)
    if filtrar_incendio and eve_c:
        df = df[df[eve_c].map(norm).str.contains("incendio", na=False)].copy()

    fecha = pd.to_datetime(df[fec_c], errors="coerce")
    out = pd.DataFrame({
        "codigo": df[cod_c].map(norm_codigo),
        "municipio": df[mun_c].map(norm) if mun_c else "",
        "fecha": fecha.values,
    })
    out["anio_mes"] = pd.to_datetime(out["fecha"]).dt.to_period("M").astype(str)
    out = out[out["codigo"] != ""]
    return out.dropna(subset=["fecha"])[["codigo", "municipio", "anio_mes"]]


def main():
    print("Cargando fuentes...")
    firms = cargar_firms(ARCHIVO_FIRMS)
    print(f"  FIRMS: {len(firms)} eventos")
    ungrd = cargar_oficial(ARCHIVO_UNGRD, DEPARTAMENTO_OBJETIVO, filtrar_incendio=True)
    print(f"  UNGRD: {len(ungrd)} reportes")
    ideam = cargar_oficial(ARCHIVO_IDEAM, DEPARTAMENTO_OBJETIVO, filtrar_incendio=False)
    print(f"  IDEAM: {len(ideam)} reportes")

    # Mapa codigo -> nombre (para mostrar en la tabla; toma el primero no vacío)
    nombres = {}
    for d in (firms, ungrd, ideam):
        for _, r in d.iterrows():
            if r["codigo"] and r["codigo"] not in nombres and r["municipio"]:
                nombres[r["codigo"]] = r["municipio"]

    # --- Conteo por codigo + mes en cada fuente ---
    def contar(d, nombre):
        return (d.groupby(["codigo", "anio_mes"]).size()
                 .reset_index(name=nombre))

    cf = contar(firms, "firms")
    cu = contar(ungrd, "ungrd")
    ci = contar(ideam, "ideam")

    tabla = cf.merge(cu, on=["codigo", "anio_mes"], how="outer") \
              .merge(ci, on=["codigo", "anio_mes"], how="outer")
    tabla[["firms", "ungrd", "ideam"]] = tabla[["firms", "ungrd", "ideam"]].fillna(0).astype(int)
    tabla.insert(1, "municipio", tabla["codigo"].map(nombres).fillna(""))
    tabla = tabla.sort_values(["anio_mes", "codigo"]).reset_index(drop=True)

    # --- Categoría de concordancia (FIRMS vs oficial combinado) ---
    oficial = (tabla["ungrd"] > 0) | (tabla["ideam"] > 0)
    detect = tabla["firms"] > 0
    tabla["categoria"] = np.select(
        [detect & oficial, detect & ~oficial, ~detect & oficial],
        ["ambos", "solo_firms", "solo_oficial"], default="ninguno")

    CARPETA_SALIDA.mkdir(parents=True, exist_ok=True)
    ruta_tabla = CARPETA_SALIDA / "concordancia_mensual.csv"
    tabla.to_csv(ruta_tabla, index=False)
    print(f"\nGuardado: {ruta_tabla} ({len(tabla)} filas codigo-mes)")
    print("\nDistribución de categorías:")
    print(tabla["categoria"].value_counts().to_string())

    # ===== GRÁFICA 1: serie temporal mensual =====
    serie = (tabla.groupby("anio_mes")[["firms", "ungrd", "ideam"]]
                  .sum().reset_index())
    serie["fecha"] = pd.to_datetime(serie["anio_mes"])
    serie = serie.sort_values("fecha")

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(serie["fecha"], serie["firms"], color=NARANJA, lw=2, label="FIRMS (satélite)")
    ax.plot(serie["fecha"], serie["ungrd"], color=VERDE, lw=1.8, label="UNGRD")
    ax.plot(serie["fecha"], serie["ideam"], color=GRIS, lw=1.8, ls="--", label="IDEAM")
    ax.set_title(f"Eventos de incendio por mes: FIRMS vs reportes oficiales\n{DEPARTAMENTO_OBJETIVO}",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Mes"); ax.set_ylabel("Nº de eventos / reportes")
    ax.legend(frameon=False); ax.grid(alpha=0.25)
    ruta_serie = CARPETA_SALIDA / "serie_temporal.png"
    fig.tight_layout(); fig.savefig(ruta_serie, dpi=150); plt.close(fig)
    print(f"Guardado: {ruta_serie}")

    # ===== GRÁFICA 2: tres matrices 2x2 de concordancia =====
    def matriz_concordancia(tabla, col_oficial, nombre_oficial, archivo):
        firms_si = tabla["firms"] > 0
        if col_oficial == "ambos":
            oficial_si = (tabla["ungrd"] > 0) | (tabla["ideam"] > 0)
        else:
            oficial_si = tabla[col_oficial] > 0

        n_ambos = int((firms_si & oficial_si).sum())
        n_solo_firms = int((firms_si & ~oficial_si).sum())
        n_solo_oficial = int((~firms_si & oficial_si).sum())
        m = np.array([[n_ambos, n_solo_firms],
                      [n_solo_oficial, 0]])

        fig, ax = plt.subplots(figsize=(7, 6))
        ax.imshow(m, cmap="Greens", aspect="auto")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels([f"{nombre_oficial}: SÍ", f"{nombre_oficial}: NO"], fontsize=11)
        ax.set_yticklabels(["FIRMS: SÍ", "FIRMS: NO"], fontsize=11)
        etiq = [["Ambos\n(validado)", f"Solo FIRMS\n(no en {nombre_oficial})"],
                [f"Solo {nombre_oficial}\n(no detectado)", "—"]]
        for r in range(2):
            for c in range(2):
                val = "—" if (r == 1 and c == 1) else str(m[r, c])
                color = "white" if m[r, c] > m.max() * 0.55 else "black"
                ax.text(c, r - 0.12, val, ha="center", va="center",
                        fontsize=20, fontweight="bold", color=color)
                ax.text(c, r + 0.18, etiq[r][c], ha="center", va="center",
                        fontsize=9, color=color)
        con_actividad = n_ambos + n_solo_firms + n_solo_oficial or 1
        acuerdo = 100 * n_ambos / con_actividad
        ax.set_title(f"Concordancia FIRMS vs {nombre_oficial}\n"
                     f"unidad: municipio-mes · {DEPARTAMENTO_OBJETIVO}",
                     fontsize=12, fontweight="bold", pad=15)
        ax.text(0.5, 1.75, f"Coincidencia: {acuerdo:.1f}%",
                transform=ax.transData, ha="center", fontsize=10, style="italic")
        ruta_matriz = CARPETA_SALIDA / archivo
        fig.tight_layout(); fig.savefig(ruta_matriz, dpi=150); plt.close(fig)
        print(f"Guardado: {ruta_matriz}  (coincidencia {acuerdo:.1f}%)")
        return acuerdo

    print()
    a_ungrd = matriz_concordancia(tabla, "ungrd", "UNGRD", "matriz_ungrd.png")
    a_ideam = matriz_concordancia(tabla, "ideam", "IDEAM", "matriz_ideam.png")
    a_ambos = matriz_concordancia(tabla, "ambos", "Oficial", "matriz_ambos.png")

    print(f"\nResumen de coincidencia:")
    print(f"  FIRMS vs UNGRD:  {a_ungrd:.1f}%")
    print(f"  FIRMS vs IDEAM:  {a_ideam:.1f}%")
    print(f"  FIRMS vs ambos:  {a_ambos:.1f}%")


if __name__ == "__main__":
    main()