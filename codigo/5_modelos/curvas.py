"""
curvas.py — Curvas de entrenamiento de las corridas finales: AUC-PR de validación y
función de pérdida (train y validación) por época.

Lee el history.csv y el resumen.json de cada corrida y arma dos figuras de
paneles pequeños (uno por modelo), para que se comparen con el mismo eje:

  curvas_auc_pr.png    1 x 3   AUC-PR de validación por época
  curvas_perdida.png   2 x 3   pérdida en train (arriba) y en validación (abajo)

Codificación (ver la skill de visualización del proyecto):
  - color = MODELO, en orden fijo (U-Net azul, DeepLab naranja, SegFormer aqua),
    el mismo de las curvas de la sección 11.4; el título del panel también lo nombra.
  - estilo de línea = SEMILLA (42 sólida, 7 guiones, 123 puntos): la identidad no
    depende solo del color, y se lee igual impresa en blanco y negro.
  - el punto marca el epoch elegido (best.pt, por val AUC-PR).
  - un solo eje por panel: AUC-PR y pérdida nunca comparten eje.
El aqua tiene contraste < 3:1 sobre el fondo; por eso cada figura va con su
tabla de valores (resumen_curvas), además del título del panel.

Uso:
    from curvas import graficar_curvas
    tabla = graficar_curvas({"unet": [(42, ".../unet/G3"), (7, ".../unet/G3_s7")], ...},
                            salida_dir="/content/runs_limpio/_resultados",
                            titulo="Entrenamiento con franja de separación")
"""

import json
import os
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# paleta categórica validada (primeras tres posiciones, válidas para todos los pares)
# slots 4-6 (amarillo, magenta, verde) para los modelos fundacionales; el
# amarillo y el magenta también quedan < 3:1, por eso cada figura va con su tabla
COLOR_MODELO = {"unet": "#2a78d6", "deeplab": "#eb6834", "segformer": "#1baf7a",
                "prithvi": "#eda100", "prithvi_cong": "#008300", "clay": "#e87ba4",
                "burnscars": "#6250d6",   # slot 7 (violeta): modelo BurnScars, zero-shot
                "prithvi_meta": "#e34948"}  # slot 8 (rojo): Prithvi FT con fecha y ubicación
NOMBRE_MODELO = {"unet": "U-Net", "deeplab": "DeepLabV3+", "segformer": "SegFormer",
                 "prithvi": "Prithvi-EO-2.0", "clay": "Clay v1.5 (congelado)",
                 "prithvi_cong": "Prithvi-EO-2.0 (congelado)",
                 "burnscars": "Prithvi BurnScars (zero-shot)",
                 "prithvi_meta": "Prithvi-EO-2.0 + metadatos",
                 # sin color propio (no hay un 9.º tono en la paleta): sale en gris
                 "prithvi_cong_meta": "Prithvi-EO-2.0 congelado + metadatos"}
ESTILO_SEMILLA = {42: "-", 7: "--", 123: ":"}
SUPERFICIE, TINTA, TINTA_2, REJILLA = "#fcfcfb", "#0b0b0b", "#52514e", "#d8d7d2"


def _estilo(semilla):
    return ESTILO_SEMILLA.get(int(semilla), "-.")


def leer_corridas(corridas):
    """{modelo: [(semilla, run_dir)]} -> {modelo: [(semilla, history, best_epoch)]}.
    Las corridas sin history.csv se saltan con aviso."""
    out = {}
    for modelo, lista in corridas.items():
        for semilla, run_dir in lista:
            h = Path(run_dir) / "history.csv"
            if not h.exists():
                print(f"  [aviso] falta {h}")
                continue
            best = None
            rj = Path(run_dir) / "resumen.json"
            if rj.exists():
                with open(rj, encoding="utf-8") as f:
                    best = json.load(f).get("best_epoch")
            out.setdefault(modelo, []).append((int(semilla), pd.read_csv(h), best))
    for modelo in out:
        out[modelo].sort(key=lambda x: list(ESTILO_SEMILLA).index(x[0])
                         if x[0] in ESTILO_SEMILLA else 99)
    return out


def _panel(ax, series, columna, color, titulo=None, ylabel=None):
    for semilla, d, best in series:
        if columna not in d.columns:
            continue
        ax.plot(d["epoch"], d[columna], color=color, linestyle=_estilo(semilla),
                linewidth=2, solid_capstyle="round")
        if best is not None and best in set(d["epoch"]):
            y = d.loc[d["epoch"] == best, columna].iloc[0]
            ax.plot(best, y, "o", color=color, markersize=8, zorder=5,
                    markeredgecolor=SUPERFICIE, markeredgewidth=2)
    if titulo:
        ax.set_title(titulo, color=TINTA, fontsize=11, pad=8)
    if ylabel:
        ax.set_ylabel(ylabel, color=TINTA_2, fontsize=9)
    ax.set_facecolor(SUPERFICIE)
    ax.tick_params(colors=TINTA_2, labelsize=9)
    ax.grid(color=REJILLA, linewidth=0.6)
    ax.set_axisbelow(True)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color(REJILLA)


def _leyenda_semillas(fig, semillas):
    manijas = [Line2D([], [], color=TINTA_2, linestyle=_estilo(s), linewidth=2,
                      label=f"semilla {s}") for s in semillas]
    manijas.append(Line2D([], [], color=TINTA_2, marker="o", linestyle="none",
                          markersize=8, markeredgecolor=SUPERFICIE, markeredgewidth=2,
                          label="epoch elegido (best.pt)"))
    fig.legend(handles=manijas, loc="lower center", ncol=len(manijas), frameon=False,
               fontsize=9, labelcolor=TINTA, bbox_to_anchor=(0.5, -0.01))


def _guardar(fig, salida_dir, archivo, rutas):
    if salida_dir:
        os.makedirs(salida_dir, exist_ok=True)
        ruta = os.path.join(salida_dir, archivo)
        fig.savefig(ruta, dpi=130, facecolor=SUPERFICIE, bbox_inches="tight")
        rutas.append(ruta)


def resumen_curvas(datos):
    """Tabla de valores (la relevancia exige que no dependan solo del color)."""
    filas = []
    for modelo, series in datos.items():
        for semilla, d, best in series:
            fila_best = d[d["epoch"] == best].iloc[0] if best in set(d["epoch"]) else d.iloc[-1]
            filas.append({
                "modelo": NOMBRE_MODELO.get(modelo, modelo), "semilla": semilla,
                "epochs": int(d["epoch"].max()), "best_epoch": best,
                "val_auc_pr_best": round(float(fila_best.get("val_auc_pr", float("nan"))), 4),
                "train_loss_best": round(float(fila_best["train_loss"]), 4),
                "val_loss_best": round(float(fila_best["val_loss"]), 4),
                "val_loss_min": round(float(d["val_loss"].min()), 4),
                "epoch_val_loss_min": int(d.loc[d["val_loss"].idxmin(), "epoch"]),
            })
    return pd.DataFrame(filas)


def graficar_curvas(corridas, salida_dir=None, titulo="", mostrar=True):
    """Dibuja y guarda las dos figuras. Devuelve la tabla de valores."""
    datos = leer_corridas(corridas)
    if not datos:
        print("No hay corridas con history.csv")
        return pd.DataFrame()
    modelos = [m for m in COLOR_MODELO if m in datos] + \
              [m for m in datos if m not in COLOR_MODELO]
    semillas = sorted({s for serie in datos.values() for s, _, _ in serie},
                      key=lambda s: list(ESTILO_SEMILLA).index(s) if s in ESTILO_SEMILLA else 99)
    rutas = []
    sufijo = f" — {titulo}" if titulo else ""

    # ---- AUC-PR de validación ------------------------------------------------
    fig, axes = plt.subplots(1, len(modelos), figsize=(4.4 * len(modelos), 4.0),
                             sharey=True, squeeze=False, facecolor=SUPERFICIE)
    for ax, m in zip(axes[0], modelos):
        _panel(ax, datos[m], "val_auc_pr", COLOR_MODELO.get(m, TINTA_2),
               NOMBRE_MODELO.get(m, m), "AUC-PR (validación)" if ax is axes[0][0] else None)
        ax.set_xlabel("Época", color=TINTA_2, fontsize=9)
    fig.suptitle(f"AUC-PR en validación por época{sufijo}", color=TINTA, fontsize=13, y=1.0)
    _leyenda_semillas(fig, semillas)
    fig.tight_layout(rect=[0, 0.07, 1, 0.97])
    _guardar(fig, salida_dir, "curvas_auc_pr.png", rutas)
    if mostrar:
        plt.show()
    plt.close(fig)

    # ---- función de pérdida: train (arriba) y validación (abajo) --------------
    fig, axes = plt.subplots(2, len(modelos), figsize=(4.4 * len(modelos), 7.2),
                             sharex="col", sharey="row", squeeze=False, facecolor=SUPERFICIE)
    for j, m in enumerate(modelos):
        color = COLOR_MODELO.get(m, TINTA_2)
        _panel(axes[0][j], datos[m], "train_loss", color, NOMBRE_MODELO.get(m, m),
               "Pérdida en train" if j == 0 else None)
        _panel(axes[1][j], datos[m], "val_loss", color, None,
               "Pérdida en validación" if j == 0 else None)
        axes[1][j].set_xlabel("Época", color=TINTA_2, fontsize=9)
    fig.suptitle(f"Función de pérdida por época{sufijo}", color=TINTA, fontsize=13, y=1.0)
    _leyenda_semillas(fig, semillas)
    fig.tight_layout(rect=[0, 0.05, 1, 0.97])
    _guardar(fig, salida_dir, "curvas_perdida.png", rutas)
    if mostrar:
        plt.show()
    plt.close(fig)

    tabla = resumen_curvas(datos)
    if salida_dir:
        tabla.to_csv(os.path.join(salida_dir, "curvas_resumen.csv"), index=False)
    for r in rutas:
        print("guardada:", r)
    return tabla
