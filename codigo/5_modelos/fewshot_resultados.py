"""
fewshot_resultados.py — Tablas y figuras del análisis few-shot.

Junta los resumen.json de runs_fewshot/k{k}/ (fewshot.py) y el punto con TODOS los
datos (las corridas finales: runs_limpio para U-Net, runs_gfm para Prithvi) y produce:

  fewshot_corridas.csv    una fila por corrida (modelo, k, semilla, métricas)
  fewshot_tabla.csv       media ± desv. entre semillas por modelo y k
  fewshot_pareadas.csv    diferencias entre modelos por k: Prithvi completo − U-Net,
                          Prithvi congelado − U-Net y completo − congelado
  fewshot_eficiencia.csv  % del AUC-PR de test con todos los datos que alcanza cada k
  figuras: fewshot_auc_pr.png (val y test contra el nº de eventos, eje log)
           fewshot_diferencias.png (diferencias en test AUC-PR contra el nº de eventos)

Comparación PAREADA en few-shot: con la misma semilla los tres modelos ven el mismo
subconjunto de eventos, así que la diferencia se calcula semilla por semilla
(media y desv. de las diferencias, t pareada). En el punto "todos" el train es el
mismo para todas las semillas y no hay pares: ahí se usa Welch, como en la tabla final.

Se lee solo resumen.json (no best.pt): el best.pt de Prithvi completo no se sube al Drive.
La conclusión se lee en TEST: en val, Prithvi sale favorecido por las zonas de val
(ver el análisis por tamaño).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

MODELOS = {"unet": ("unet", "G3"), "prithvi": ("prithvi", "FT_5e-6"),
           "prithvi_cong": ("prithvi", "CONG_6e-4")}
PARES = [("prithvi", "unet"), ("prithvi_cong", "unet"), ("prithvi", "prithvi_cong")]
SEMILLAS = [42, 7, 123]
METRICAS = ["val_auc_pr", "val_iou_umbral", "test_auc_pr", "test_iou_umbral", "test_f1_umbral"]


def config_id(cid, semilla):
    return cid if semilla == 42 else f"{cid}_s{semilla}"


def fila_resumen(rj, alias, k, eventos):
    with open(rj, encoding="utf-8") as f:
        r = json.load(f)
    c, vb = r.get("config", {}), r.get("val_best", {})
    vu, t, tu = r.get("val_umbral_val") or {}, r.get("test", {}), r.get("test_umbral_val") or {}
    return {"model": alias, "k": k, "eventos": eventos, "semilla": c.get("semilla"),
            "config_id": r.get("config_id"), "run_dir": str(rj.parent),
            "n_train": c.get("n_train"), "best_epoch": r.get("best_epoch"),
            "duracion_min": r.get("duracion_min"), "umbral_val": r.get("umbral_val"),
            "val_auc_pr": vb.get("auc_pr"), "val_iou_umbral": vu.get("iou"),
            "test_auc_pr": t.get("auc_pr"), "test_iou_umbral": tu.get("iou"),
            "test_f1_umbral": tu.get("f1")}


def buscar(bases, *partes):
    for b in bases:
        rj = Path(b).joinpath(*partes, "resumen.json")
        if rj.exists():
            return rj
    return None


def leer(bases_fewshot, bases_unet, bases_gfm, eventos_todos, ks):
    filas, faltan = [], []
    for k in ks:
        for alias, (carpeta, cid) in MODELOS.items():
            for s in SEMILLAS:
                rj = buscar(bases_fewshot, f"k{k}", carpeta, config_id(cid, s))
                if rj is None:
                    faltan.append(f"k{k}/{alias}/s{s}")
                    continue
                filas.append(fila_resumen(rj, alias, str(k), k))
    for alias, (carpeta, cid) in MODELOS.items():
        bases = bases_unet if alias == "unet" else bases_gfm
        for s in SEMILLAS:
            rj = buscar(bases, carpeta, config_id(cid, s))
            if rj is None:
                faltan.append(f"todos/{alias}/s{s}")
                continue
            filas.append(fila_resumen(rj, alias, "todos", eventos_todos))
    if faltan:
        print(f"[aviso] faltan {len(faltan)} corridas: {', '.join(faltan[:12])}"
              f"{' ...' if len(faltan) > 12 else ''}")
    return pd.DataFrame(filas)


def tabla(df):
    g = df.groupby(["eventos", "k", "model"])
    out = g[METRICAS].agg(["mean", "std"])
    out.columns = [f"{m}_{a}" for m, a in out.columns]
    out["semillas"] = g.size()
    out["n_train_medio"] = g["n_train"].mean().round(0)
    return out.reset_index().sort_values(["eventos", "model"])


def pareadas(df, metricas=("test_auc_pr", "test_iou_umbral", "val_auc_pr")):
    from scipy import stats
    filas = []
    for (eventos, k), sub in df.groupby(["eventos", "k"]):
        for a, b in PARES:
            xa = sub[sub["model"] == a].set_index("semilla")
            xb = sub[sub["model"] == b].set_index("semilla")
            comunes = sorted(set(xa.index) & set(xb.index))
            if not comunes:
                continue
            for m in metricas:
                va, vb = xa.loc[comunes, m].astype(float), xb.loc[comunes, m].astype(float)
                if k == "todos":            # mismo train para todas las semillas: sin pares
                    d = va.mean() - vb.mean()
                    sd = max(va.std(ddof=1), vb.std(ddof=1)) if len(comunes) > 1 else np.nan
                    p = stats.ttest_ind(va, vb, equal_var=False).pvalue if len(comunes) > 1 else np.nan
                    prueba = "Welch"
                else:
                    dif = va.values - vb.values
                    d = dif.mean()
                    sd = dif.std(ddof=1) if len(dif) > 1 else np.nan
                    p = stats.ttest_rel(va, vb).pvalue if len(dif) > 1 else np.nan
                    prueba = "t pareada"
                filas.append({"eventos": eventos, "k": k, "par": f"{a} − {b}", "a": a, "b": b,
                              "metrica": m, "delta": d, "desv": sd, "p": p, "prueba": prueba,
                              "semillas": len(comunes),
                              "lectura": ("sin desviación" if pd.isna(sd) else
                                          f"{a} mejor" if d > sd else
                                          f"{b} mejor" if -d > sd else "empate")})
    return pd.DataFrame(filas).sort_values(["metrica", "par", "eventos"])


def eficiencia(df):
    """% del AUC-PR de test con todos los datos (media) que logra cada modelo en cada k."""
    mu = df.groupby(["model", "eventos", "k"])["test_auc_pr"].mean().reset_index()
    todos = mu[mu["k"] == "todos"].set_index("model")["test_auc_pr"]
    mu["pct_de_todos"] = [100 * v / todos.get(m, np.nan) for m, v in
                          zip(mu["model"], mu["test_auc_pr"])]
    return mu.pivot_table(index=["eventos", "k"], columns="model",
                          values="pct_de_todos").round(1).reset_index()


def graficar(tab, par, salida):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from curvas import COLOR_MODELO, NOMBRE_MODELO, SUPERFICIE, TINTA, TINTA_2, REJILLA

    def estilo(ax, titulo, ylabel):
        ax.set_title(titulo, color=TINTA, fontsize=11, pad=8)
        ax.set_ylabel(ylabel, color=TINTA_2, fontsize=9)
        ax.set_xlabel("Eventos de entrenamiento (escala log)", color=TINTA_2, fontsize=9)
        ax.set_xscale("log")
        ax.set_facecolor(SUPERFICIE)
        ax.tick_params(colors=TINTA_2, labelsize=8)
        ax.grid(color=REJILLA, linewidth=0.6)
        ax.set_axisbelow(True)
        for lado in ("top", "right"):
            ax.spines[lado].set_visible(False)
        for lado in ("left", "bottom"):
            ax.spines[lado].set_color(REJILLA)

    xs = sorted(tab["eventos"].unique())
    etiquetas = [("todos\n(" + str(x) + ")") if str(x) not in set(tab["k"]) else str(x)
                 for x in xs]
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)

    # 1) AUC-PR contra el nº de eventos: val y test, cada uno con su eje
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), facecolor=SUPERFICIE)
    for ax, (m_col, titulo) in zip(axes, [("test_auc_pr", "Test"), ("val_auc_pr", "Validación")]):
        for m in MODELOS:
            s = tab[tab["model"] == m].sort_values("eventos")
            if s.empty:
                continue
            color = COLOR_MODELO.get(m, TINTA_2)
            mu, sd = s[f"{m_col}_mean"], s[f"{m_col}_std"].fillna(0)
            ax.fill_between(s["eventos"], mu - sd, mu + sd, color=color, alpha=0.15, linewidth=0)
            ax.plot(s["eventos"], mu, color=color, linewidth=2, marker="o", markersize=7,
                    markeredgecolor=SUPERFICIE, markeredgewidth=1.5,
                    label=NOMBRE_MODELO.get(m, m))
        estilo(ax, titulo, "AUC-PR (media ± desv.)")
        ax.set_xticks(xs, etiquetas)
        ax.minorticks_off()
    manijas, nombres = axes[0].get_legend_handles_labels()
    fig.legend(manijas, nombres, loc="lower center", ncol=len(nombres), frameon=False,
               fontsize=9, labelcolor=TINTA, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("AUC-PR según la cantidad de eventos de entrenamiento", color=TINTA, fontsize=13)
    fig.tight_layout(rect=[0, 0.08, 1, 0.95])
    fig.savefig(salida / "fewshot_auc_pr.png", dpi=130, facecolor=SUPERFICIE, bbox_inches="tight")
    plt.close(fig)

    # 2) diferencias en test AUC-PR: frente a U-Net, y el aporte del fine-tuning
    d = par[par["metrica"] == "test_auc_pr"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), facecolor=SUPERFICIE)
    for m in ("prithvi", "prithvi_cong"):
        s = d[(d["a"] == m) & (d["b"] == "unet")].sort_values("eventos")
        if not s.empty:
            axes[0].errorbar(s["eventos"], s["delta"], yerr=s["desv"].fillna(0),
                             color=COLOR_MODELO.get(m, TINTA_2), marker="o", markersize=7,
                             linewidth=2, capsize=3, label=NOMBRE_MODELO.get(m, m),
                             markeredgecolor=SUPERFICIE, markeredgewidth=1.5)
    s = d[(d["a"] == "prithvi") & (d["b"] == "prithvi_cong")].sort_values("eventos")
    if not s.empty:
        axes[1].errorbar(s["eventos"], s["delta"], yerr=s["desv"].fillna(0), color=TINTA_2,
                         marker="o", markersize=7, linewidth=2, capsize=3,
                         markeredgecolor=SUPERFICIE, markeredgewidth=1.5)
    for ax, titulo, ylabel in [
            (axes[0], "Frente a U-Net (> 0: mejor que U-Net)", "Δ test AUC-PR"),
            (axes[1], "Prithvi completo − Prithvi congelado", "Δ test AUC-PR")]:
        ax.axhline(0, color=TINTA_2, linewidth=1)
        estilo(ax, titulo, ylabel)
        ax.set_xticks(xs, etiquetas)
        ax.minorticks_off()
    manijas, nombres = axes[0].get_legend_handles_labels()
    if manijas:
        fig.legend(manijas, nombres, loc="lower center", ncol=len(nombres), frameon=False,
                   fontsize=9, labelcolor=TINTA, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("Diferencias en test (barra: desv. de la diferencia pareada; en «todos», "
                 "la mayor desv.)", color=TINTA, fontsize=12)
    fig.tight_layout(rect=[0, 0.08, 1, 0.95])
    fig.savefig(salida / "fewshot_diferencias.png", dpi=130, facecolor=SUPERFICIE,
                bbox_inches="tight")
    plt.close(fig)
    print("Figuras en", salida)


def resultados_fewshot(bases_fewshot, bases_unet, bases_gfm, subconjuntos_csv, salida,
                       ks=(10, 25, 50, 100, 250)):
    sub = pd.read_csv(subconjuntos_csv)
    eventos_todos = int(sub.loc[sub["k"].astype(str) == "todos", "eventos"].iloc[0])
    df = leer(bases_fewshot, bases_unet, bases_gfm, eventos_todos, ks)
    if df.empty:
        raise SystemExit("No hay corridas few-shot ni completas")
    tab, par, efi = tabla(df), pareadas(df), eficiencia(df)
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    df.to_csv(salida / "fewshot_corridas.csv", index=False)
    tab.to_csv(salida / "fewshot_tabla.csv", index=False)
    par.to_csv(salida / "fewshot_pareadas.csv", index=False)
    efi.to_csv(salida / "fewshot_eficiencia.csv", index=False)
    graficar(tab, par, salida / "figuras")

    pd.set_option("display.width", 220)
    print("\nTest AUC-PR (media ± desv.) por nº de eventos:")
    vista = tab.assign(celda=tab["test_auc_pr_mean"].round(4).astype(str) + " ± "
                       + tab["test_auc_pr_std"].round(4).astype(str))
    print(vista.pivot_table(index=["eventos", "k"], columns="model", values="celda",
                            aggfunc="first").to_string())
    print("\nDiferencias en test AUC-PR:")
    d = par[par["metrica"] == "test_auc_pr"]
    print(d.assign(celda=d["delta"].round(4).astype(str) + " (p=" + d["p"].round(3).astype(str)
                   + ", " + d["lectura"] + ")")
           .pivot_table(index=["eventos", "k"], columns="par", values="celda", aggfunc="first")
           .to_string())
    print("\n% del test AUC-PR con todos los datos:")
    print(efi.to_string(index=False))
    return {"corridas": df, "tabla": tab, "pareadas": par, "eficiencia": efi}
