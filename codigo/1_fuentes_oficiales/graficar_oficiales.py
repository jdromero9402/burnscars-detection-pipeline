#!/usr/bin/env python3
"""
Gráficas descriptivas de los archivos limpios de IDEAM y UNGRD.

Genera 8 imágenes:

INDIVIDUALES (una tanda por cada archivo, con prefijo ideam_/ungrd_):
  1_total_departamento_hectareas.png    -> top 15 deptos por hectáreas
  2_total_departamento_ocurrencias.png  -> top 15 deptos por nº de incendios
  3_anual_departamento_hectareas.png    -> por año, depto líder en hectáreas
  4_anual_departamento_ocurrencias.png  -> por año, depto líder en ocurrencias

COMPARATIVAS (IDEAM vs UNGRD):
  comp_1_departamento_area.png          -> top 15 deptos por hectáreas, ambas fuentes
  comp_2_departamento_ocurrencias.png   -> top 15 deptos por ocurrencias, ambas fuentes
  comp_3_anual_area.png                 -> hectáreas totales por año, ambas fuentes
  comp_4_anual_ocurrencias.png          -> nº de incendios por año, ambas fuentes

Espera archivos limpios con columnas:
    FECHA (YYYY-MM-DD), DEPARTAMENTO, MUNICIPIO, CODIGO_MUNICIPIO, HECTAREAS

Requisitos:
    pip install pandas numpy matplotlib

Uso:
    python codigo/1_fuentes_oficiales/graficar_oficiales.py
    (desde cualquier carpeta; salidas en resultados/graficas_oficiales/)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =====================================================================
# CONFIG
# =====================================================================
RAIZ = Path(__file__).resolve().parents[2]
DATOS = RAIZ / "datos"
RESULTADOS = RAIZ / "resultados"

ARCHIVO_IDEAM = DATOS / "procesados/oficiales_limpios/ideam.csv"
ARCHIVO_UNGRD = DATOS / "procesados/oficiales_limpios/ungrd.csv"
CARPETA_SALIDA = RESULTADOS / "graficas_oficiales"
TOP_N = 15

# Paleta
VERDE = "#2E5A3E"
NARANJA = "#D35400"
GRIS = "#7F8C8D"


def cargar(ruta):
    """Carga un archivo limpio y agrega columna de año."""
    df = pd.read_csv(ruta, dtype={"CODIGO_MUNICIPIO": str})
    df["FECHA"] = pd.to_datetime(df["FECHA"], errors="coerce")
    df["anio"] = df["FECHA"].dt.year
    df["HECTAREAS"] = pd.to_numeric(df["HECTAREAS"], errors="coerce").fillna(0)
    df["DEPARTAMENTO"] = df["DEPARTAMENTO"].astype(str).str.strip().str.title()
    return df.dropna(subset=["anio"])


# ---------------------------------------------------------------------
# Gráficas individuales
# ---------------------------------------------------------------------
def g1_total_dep_hectareas(df, fuente, prefijo):
    s = (df.groupby("DEPARTAMENTO")["HECTAREAS"].sum()
           .sort_values(ascending=False).head(TOP_N))
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(s.index[::-1], s.values[::-1], color=VERDE)
    ax.set_title(f"{fuente}: top {TOP_N} departamentos por hectáreas afectadas",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Hectáreas totales"); ax.grid(axis="x", alpha=0.25)
    fig.tight_layout(); fig.savefig(CARPETA_SALIDA / f"{prefijo}1_total_departamento_hectareas.png", dpi=150)
    plt.close(fig)


def g2_total_dep_ocurrencias(df, fuente, prefijo):
    s = (df.groupby("DEPARTAMENTO").size()
           .sort_values(ascending=False).head(TOP_N))
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(s.index[::-1], s.values[::-1], color=NARANJA)
    ax.set_title(f"{fuente}: top {TOP_N} departamentos por nº de incendios",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Nº de registros"); ax.grid(axis="x", alpha=0.25)
    fig.tight_layout(); fig.savefig(CARPETA_SALIDA / f"{prefijo}2_total_departamento_ocurrencias.png", dpi=150)
    plt.close(fig)


def _lider_por_anio(df, valor):
    """Devuelve DataFrame: por año, el departamento con mayor <valor>."""
    if valor == "hectareas":
        g = df.groupby(["anio", "DEPARTAMENTO"])["HECTAREAS"].sum().reset_index(name="v")
    else:
        g = df.groupby(["anio", "DEPARTAMENTO"]).size().reset_index(name="v")
    idx = g.groupby("anio")["v"].idxmax()
    return g.loc[idx].sort_values("anio")


def g3_anual_lider_hectareas(df, fuente, prefijo):
    lid = _lider_por_anio(df, "hectareas")
    fig, ax = plt.subplots(figsize=(12, 6))
    barras = ax.bar(lid["anio"].astype(int).astype(str), lid["v"], color=VERDE)
    for b, dep in zip(barras, lid["DEPARTAMENTO"]):
        ax.text(b.get_x() + b.get_width()/2, b.get_height(), dep,
                ha="center", va="bottom", fontsize=8, rotation=45)
    ax.set_title(f"{fuente}: departamento líder en hectáreas por año",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Año"); ax.set_ylabel("Hectáreas del líder"); ax.grid(axis="y", alpha=0.25)
    fig.tight_layout(); fig.savefig(CARPETA_SALIDA / f"{prefijo}3_anual_departamento_hectareas.png", dpi=150)
    plt.close(fig)


def g4_anual_lider_ocurrencias(df, fuente, prefijo):
    lid = _lider_por_anio(df, "ocurrencias")
    fig, ax = plt.subplots(figsize=(12, 6))
    barras = ax.bar(lid["anio"].astype(int).astype(str), lid["v"], color=NARANJA)
    for b, dep in zip(barras, lid["DEPARTAMENTO"]):
        ax.text(b.get_x() + b.get_width()/2, b.get_height(), dep,
                ha="center", va="bottom", fontsize=8, rotation=45)
    ax.set_title(f"{fuente}: departamento líder en nº de incendios por año",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Año"); ax.set_ylabel("Nº incendios del líder"); ax.grid(axis="y", alpha=0.25)
    fig.tight_layout(); fig.savefig(CARPETA_SALIDA / f"{prefijo}4_anual_departamento_ocurrencias.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------
# Gráficas comparativas
# ---------------------------------------------------------------------
def comp_departamento(ideam, ungrd, valor, archivo, titulo, xlabel):
    if valor == "hectareas":
        si = ideam.groupby("DEPARTAMENTO")["HECTAREAS"].sum()
        su = ungrd.groupby("DEPARTAMENTO")["HECTAREAS"].sum()
    else:
        si = ideam.groupby("DEPARTAMENTO").size()
        su = ungrd.groupby("DEPARTAMENTO").size()
    # top N por el total combinado
    total = (si.add(su, fill_value=0)).sort_values(ascending=False).head(TOP_N)
    deps = total.index[::-1]
    vi = [si.get(d, 0) for d in deps]
    vu = [su.get(d, 0) for d in deps]

    y = np.arange(len(deps)); h = 0.4
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(y + h/2, vi, height=h, color=VERDE, label="IDEAM")
    ax.barh(y - h/2, vu, height=h, color=NARANJA, label="UNGRD")
    ax.set_yticks(y); ax.set_yticklabels(deps)
    ax.set_title(titulo, fontsize=13, fontweight="bold")
    ax.set_xlabel(xlabel); ax.legend(frameon=False); ax.grid(axis="x", alpha=0.25)
    fig.tight_layout(); fig.savefig(CARPETA_SALIDA / archivo, dpi=150); plt.close(fig)


def comp_anual(ideam, ungrd, valor, archivo, titulo, ylabel):
    if valor == "hectareas":
        si = ideam.groupby("anio")["HECTAREAS"].sum()
        su = ungrd.groupby("anio")["HECTAREAS"].sum()
    else:
        si = ideam.groupby("anio").size()
        su = ungrd.groupby("anio").size()
    anios = sorted(set(si.index) | set(su.index))
    vi = [si.get(a, 0) for a in anios]
    vu = [su.get(a, 0) for a in anios]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(anios, vi, marker="o", color=VERDE, lw=2, label="IDEAM")
    ax.plot(anios, vu, marker="s", color=NARANJA, lw=2, label="UNGRD")
    ax.set_title(titulo, fontsize=13, fontweight="bold")
    ax.set_xlabel("Año"); ax.set_ylabel(ylabel)
    ax.legend(frameon=False); ax.grid(alpha=0.25)
    ax.set_xticks(anios); ax.set_xticklabels([str(int(a)) for a in anios], rotation=45)
    fig.tight_layout(); fig.savefig(CARPETA_SALIDA / archivo, dpi=150); plt.close(fig)


def tanda_individual(df, fuente, prefijo):
    g1_total_dep_hectareas(df, fuente, prefijo)
    g2_total_dep_ocurrencias(df, fuente, prefijo)
    g3_anual_lider_hectareas(df, fuente, prefijo)
    g4_anual_lider_ocurrencias(df, fuente, prefijo)
    print(f"  {fuente}: 4 gráficas individuales generadas (prefijo '{prefijo}')")


def main():
    CARPETA_SALIDA.mkdir(parents=True, exist_ok=True)
    print("Cargando archivos limpios...")
    ideam = cargar(ARCHIVO_IDEAM)
    ungrd = cargar(ARCHIVO_UNGRD)
    print(f"  IDEAM: {len(ideam)} registros | UNGRD: {len(ungrd)} registros")

    print("Generando gráficas individuales...")
    tanda_individual(ideam, "IDEAM", "ideam_")
    tanda_individual(ungrd, "UNGRD", "ungrd_")

    print("Generando gráficas comparativas...")
    comp_departamento(ideam, ungrd, "hectareas", "comp_1_departamento_area.png",
                      f"IDEAM vs UNGRD: top {TOP_N} departamentos por hectáreas", "Hectáreas totales")
    comp_departamento(ideam, ungrd, "ocurrencias", "comp_2_departamento_ocurrencias.png",
                      f"IDEAM vs UNGRD: top {TOP_N} departamentos por nº de incendios", "Nº de registros")
    comp_anual(ideam, ungrd, "hectareas", "comp_3_anual_area.png",
               "IDEAM vs UNGRD: hectáreas totales por año", "Hectáreas")
    comp_anual(ideam, ungrd, "ocurrencias", "comp_4_anual_ocurrencias.png",
               "IDEAM vs UNGRD: nº de incendios por año", "Nº de incendios")
    print("  4 gráficas comparativas generadas (prefijo 'comp_')")
    print("\nListo: 12 imágenes en total (4 IDEAM + 4 UNGRD + 4 comparativas)")


if __name__ == "__main__":
    main()