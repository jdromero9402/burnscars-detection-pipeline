"""
analisis_tamano.py — Métricas por TAMAÑO DE INCENDIO, en val y en test, para las
corridas finales de todos los modelos (tradicionales y GFM).

Pregunta: en validación los modelos fundacionales superan a U-Net y en test no.
Val tiene incendios más pequeños (mediana ~650 ha frente a ~1270 en test) y menos
quemado (2.6 % frente a 4.1 %). Si cada modelo rinde distinto según el tamaño de la
cicatriz, esa diferencia de composición explicaría la inversión. Aquí se mide el
rendimiento DENTRO de cada estrato de tamaño, en los dos splits.

Paso 1 (GPU, una vez por corrida y split): para CADA tesela se guarda el histograma
de probabilidades por clase (los mismos 1000 bins que metrics.SegMetrics) en
<salida>/hist/<modelo>__<config_id>__<split>.npz. Sumando los histogramas de
cualquier grupo de teselas salen sus métricas exactas (AUC-PR, AUC-ROC e IoU/F1
a cualquier umbral que coincida con un borde de bin, como 0.5 y umbral_val), sin
volver a inferir. Se cachea: relanzar no repite la inferencia.
Control: la suma de todas las teselas tiene que reproducir el AUC-PR del
resumen.json de la corrida (test -> "test", val -> "val_best"); si no, avisa.

Paso 2 (CPU): agrupa las teselas con inventario_teselas.csv y calcula las métricas.
Dos vistas:
  evento  área quemada del EVENTO al que pertenece la tesela (suma de ha_quemadas
          de sus teselas en el dataset). Estratos: cuartiles de los eventos de
          val + test (o --cortes-evento). Es el "tamaño del incendio".
  tesela  área quemada de la propia tesela: <10 ha (negativa), 10-80 ha
          (cicatriz pequeña), >=80 ha (grande), los mismos cortes de
          dataset.ESTRATOS_HA (muestreo ponderado).
El AUC-PR de cada estrato tiene como línea base SU prevalencia, que cambia entre
estratos: se compara entre MODELOS dentro de un estrato, no entre estratos.

Salidas en --salida:
  metricas_por_estrato.csv   una fila por corrida x split x vista x estrato
  resumen_por_estrato.csv    media ± desv. entre semillas por modelo
  composicion.csv            teselas, eventos y % del quemado de cada estrato, val y test
  delta_vs_<ref>.csv         modelo − referencia por estrato (media, desv. máx., lectura)
  figuras/auc_pr_<vista>.png y figuras/delta_auc_pr_<vista>.png

Uso (Colab):
    !python analisis_tamano.py --corridas corridas.csv --data-root /content/dataset_teselado \\
        --salida /content/runs_gfm/_resultados/por_tamano --pesos-clay <Drive>/pesos/clay.pt --amp
`corridas.csv` necesita las columnas model, config_id, semilla y run_dir (el formato de
corridas_finales_*.csv de tabla_final.py). `model` puede ser un alias
(p. ej. prithvi_cong): la arquitectura se lee de best.pt.
"""

import gc
import math
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from metrics import BINS_DEFECTO, auc_desde_histograma
from cargar_corrida import cargar_corrida, leer_resumen, PESOS_CLAY_DEF

BINS = BINS_DEFECTO
CORTES_TESELA = (10.0, 80.0)          # = dataset.ESTRATOS_HA
ETIQUETAS_TESELA = ["negativa (<10 ha)", "pequeña (10-80 ha)", "grande (>=80 ha)"]
METRICAS = ["auc_pr", "auc_roc", "iou_umbral", "f1_umbral", "precision_umbral",
            "recall_umbral", "iou_05"]


# ----------------------------------------------------------------------------
# Paso 1: histogramas por tesela
# ----------------------------------------------------------------------------

@torch.no_grad()
def histogramas_por_tesela(modelo, ds, device, usar_amp, batch_size, num_workers):
    """(hist_pos, hist_neg) uint16 [n_teselas, BINS] en el orden de ds.nombres.
    Mismo binning que SegMetrics.update: bin = clamp(floor(prob*BINS))."""
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True)
    pos, neg = [], []
    for img, msk in loader:
        img = img.to(device, non_blocking=True)
        msk = msk.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=usar_amp):
            logits = modelo(img)
        prob = torch.sigmoid(logits.float())
        b = prob.shape[0]
        idx = torch.clamp((prob * BINS).long(), 0, BINS - 1).reshape(b, -1)
        idx = idx + torch.arange(b, device=device)[:, None] * BINS   # bin propio por tesela
        es_pos = (msk >= 0.5).reshape(b, -1)
        pos.append(torch.bincount(idx[es_pos], minlength=b * BINS).reshape(b, BINS).cpu())
        neg.append(torch.bincount(idx[~es_pos], minlength=b * BINS).reshape(b, BINS).cpu())
    # una tesela de 224x224 tiene 50 176 px: cabe en uint16
    return (torch.cat(pos).numpy().astype(np.uint16),
            torch.cat(neg).numpy().astype(np.uint16))


def ruta_hist(salida, fila, split):
    return Path(salida) / "hist" / f"{fila['model']}__{fila['config_id']}__{split}.npz"


def calcular_histogramas(corridas, splits, args, device):
    usar_amp = args.amp and device.type == "cuda"
    for _, fila in corridas.iterrows():
        faltan = [s for s in splits if not ruta_hist(args.salida, fila, s).exists()]
        if not faltan:
            print(f"[cache] {fila['model']}/{fila['config_id']}")
            continue
        for split in faltan:
            modelo, ds, ckpt, resumen = cargar_corrida(fila["run_dir"], args.data_root, split,
                                                       device, args.pesos_clay)
            print(f"[{fila['model']}/{fila['config_id']}] {split}: {len(ds)} teselas "
                  f"({ckpt['model_name']})", flush=True)
            hp, hn = histogramas_por_tesela(modelo, ds, device, usar_amp,
                                            args.batch_size, args.num_workers)
            controlar(hp, hn, resumen, split, fila)
            destino = ruta_hist(args.salida, fila, split)
            destino.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(destino, nombres=np.array(ds.nombres), hist_pos=hp, hist_neg=hn)
            del modelo, ds
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()


def controlar(hp, hn, resumen, split, fila):
    """El conjunto completo debe reproducir el AUC-PR que se midió al entrenar."""
    ref = (resumen.get("test") if split == "test" else resumen.get("val_best")) or {}
    auc, _, _ = auc_desde_histograma(hp.sum(0), hn.sum(0))
    r = ref.get("auc_pr")
    if r is None:
        return
    marca = "OK" if abs(auc - r) <= 0.002 else "!! NO COINCIDE: ¿data-root/stats distintos?"
    print(f"    control {split}: AUC-PR {auc:.4f} vs resumen.json {r:.4f}  {marca}")


# ----------------------------------------------------------------------------
# Paso 2: estratos y métricas
# ----------------------------------------------------------------------------

def redondear(x):
    """Corte "redondo" a 2 cifras significativas (p. ej. 1234 -> 1200)."""
    if x <= 0:
        return 0.0
    e = 10 ** (math.floor(math.log10(x)) - 1)
    return float(round(x / e) * e)


def estratos(inventario, splits, cortes_evento=None):
    """DataFrame nombre, split, evento, ha_tesela, ha_evento, estrato_evento,
    estrato_tesela, más los cortes de evento usados."""
    inv = pd.read_csv(inventario)
    inv = inv[inv["split"].isin(splits)].copy()
    inv["ha_tesela"] = inv["ha_quemadas"].astype(float)
    inv["ha_evento"] = inv.groupby(["split", "evento"])["ha_tesela"].transform("sum")
    if cortes_evento is None:
        por_evento = inv.groupby(["split", "evento"])["ha_evento"].first()
        cortes_evento = [redondear(q) for q in np.quantile(por_evento, [0.25, 0.5, 0.75])]
    cortes_evento = sorted(set(cortes_evento))
    lim = [0] + cortes_evento
    etiquetas = ([f"<{cortes_evento[0]:g} ha"]
                 + [f"{a:g}-{b:g} ha" for a, b in zip(lim[1:-1], lim[2:])]
                 + [f">={cortes_evento[-1]:g} ha"])
    inv["estrato_evento"] = pd.Categorical(
        [etiquetas[i] for i in np.digitize(inv["ha_evento"], cortes_evento)],
        categories=etiquetas, ordered=True)
    inv["estrato_tesela"] = pd.Categorical(
        [ETIQUETAS_TESELA[i] for i in np.digitize(inv["ha_tesela"], CORTES_TESELA)],
        categories=ETIQUETAS_TESELA, ordered=True)
    return inv, cortes_evento


def metricas_de(hp, hn, umbral):
    """Métricas a nivel de conjunto a partir de los histogramas sumados de un grupo
    (mismas fórmulas que SegMetrics.compute)."""
    eps = 1e-8
    hp, hn = hp.astype(np.float64), hn.astype(np.float64)
    n_pos = hp.sum()
    auc_pr, auc_roc, _ = auc_desde_histograma(hp, hn)

    def en(t):
        b = int(round(t * BINS))           # umbral_val y 0.5 caen en bordes de bin
        tp, fp = hp[b:].sum(), hn[b:].sum()
        fn = n_pos - tp
        p, r = tp / (tp + fp + eps), tp / (tp + fn + eps)
        return tp / (tp + fp + fn + eps), 2 * p * r / (p + r + eps), p, r

    iou_u, f1_u, p_u, r_u = en(umbral)
    return {"auc_pr": auc_pr, "auc_roc": auc_roc, "iou_umbral": iou_u, "f1_umbral": f1_u,
            "precision_umbral": p_u, "recall_umbral": r_u, "iou_05": en(0.5)[0]}


def metricas_por_estrato(corridas, splits, inv, salida):
    filas = []
    por_nombre = {(r.split, r.nombre): r for r in inv.itertuples()}
    for _, fila in corridas.iterrows():
        umbral = leer_resumen(fila["run_dir"]).get("umbral_val") or 0.5
        for split in splits:
            z = np.load(ruta_hist(salida, fila, split))
            nombres = list(z["nombres"])
            info = [por_nombre.get((split, n)) for n in nombres]
            faltan = sum(i is None for i in info)
            if faltan:
                print(f"[aviso] {faltan} teselas de {split} no están en el inventario: se omiten")
            for vista in ("evento", "tesela"):
                col = f"estrato_{vista}"
                etiquetas = list(inv[col].cat.categories)
                grupos = np.array([etiquetas.index(getattr(i, col)) if i is not None else -1
                                   for i in info])
                eventos = np.array([i.evento if i is not None else "" for i in info])
                for k, est in enumerate(etiquetas):
                    sel = grupos == k
                    hp, hn = z["hist_pos"][sel].sum(0), z["hist_neg"][sel].sum(0)
                    n_pos, n_tot = float(hp.sum()), float(hp.sum() + hn.sum())
                    filas.append({
                        "model": fila["model"], "config_id": fila["config_id"],
                        "semilla": fila["semilla"], "split": split, "vista": vista,
                        "estrato": est, "orden": k, "n_teselas": int(sel.sum()),
                        "n_eventos": len(set(eventos[sel])), "px_quemados": int(n_pos),
                        "prevalencia": n_pos / n_tot if n_tot else float("nan"),
                        "umbral_val": umbral, **metricas_de(hp, hn, umbral)})
    return pd.DataFrame(filas)


def resumir(df):
    g = df.groupby(["vista", "split", "orden", "estrato", "model"], observed=True)
    out = g[METRICAS].agg(["mean", "std"])
    out.columns = [f"{m}_{a}" for m, a in out.columns]
    out = out.join(g[["n_teselas", "n_eventos", "prevalencia"]].first())
    out["semillas"] = g.size()
    return out.reset_index()


def deltas(res, ref):
    """modelo − ref por estrato, con la desviación máxima entre los dos."""
    filas = []
    for (vista, split, orden, est), sub in res.groupby(["vista", "split", "orden", "estrato"],
                                                        observed=True):
        sub = sub.set_index("model")
        if ref not in sub.index:
            continue
        for m in sub.index:
            if m == ref:
                continue
            for met in ("auc_pr", "iou_umbral"):
                dif = sub.loc[m, f"{met}_mean"] - sub.loc[ref, f"{met}_mean"]
                ruido = max(sub.loc[m, f"{met}_std"], sub.loc[ref, f"{met}_std"])
                filas.append({
                    "vista": vista, "split": split, "orden": orden, "estrato": est,
                    "model": m, "metrica": met, "delta": dif, "desv_max": ruido,
                    "lectura": ("sin desviación" if pd.isna(ruido) else
                                f"{m} mejor" if dif > ruido else
                                f"{ref} mejor" if -dif > ruido else "empate")})
    return pd.DataFrame(filas)


def composicion(inv):
    filas = []
    for vista in ("evento", "tesela"):
        col = f"estrato_{vista}"
        for split, sub in inv.groupby("split"):
            total = sub["ha_tesela"].sum()
            for k, (est, s) in enumerate(sub.groupby(col, observed=False)):
                filas.append({"vista": vista, "split": split, "orden": k, "estrato": est,
                              "n_teselas": len(s), "n_eventos": s["evento"].nunique(),
                              "ha_quemadas": round(s["ha_tesela"].sum(), 1),
                              "pct_del_quemado": round(100 * s["ha_tesela"].sum() / total, 1)
                              if total else float("nan")})
    return pd.DataFrame(filas)


# ----------------------------------------------------------------------------
# Figuras
# ----------------------------------------------------------------------------

def graficar(res, dl, ref, salida):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from curvas import COLOR_MODELO, NOMBRE_MODELO, SUPERFICIE, TINTA, TINTA_2, REJILLA

    def estilo(ax, titulo, ylabel=None):
        ax.set_title(titulo, color=TINTA, fontsize=11, pad=8)
        if ylabel:
            ax.set_ylabel(ylabel, color=TINTA_2, fontsize=9)
        ax.set_facecolor(SUPERFICIE)
        ax.tick_params(colors=TINTA_2, labelsize=8)
        ax.grid(color=REJILLA, linewidth=0.6, axis="y")
        ax.set_axisbelow(True)
        for lado in ("top", "right"):
            ax.spines[lado].set_visible(False)
        for lado in ("left", "bottom"):
            ax.spines[lado].set_color(REJILLA)

    modelos = [m for m in COLOR_MODELO if m in set(res["model"])] + \
              [m for m in sorted(set(res["model"])) if m not in COLOR_MODELO]
    figdir = Path(salida) / "figuras"
    figdir.mkdir(parents=True, exist_ok=True)
    splits = [s for s in ("val", "test") if s in set(res["split"])]

    for vista in ("evento", "tesela"):
        r = res[res["vista"] == vista]
        etiquetas = list(r.sort_values("orden")["estrato"].drop_duplicates())
        x = np.arange(len(etiquetas))

        # 1) AUC-PR por estrato, un panel por split
        fig, axes = plt.subplots(1, len(splits), figsize=(5.2 * len(splits), 4.2),
                                 sharey=True, squeeze=False, facecolor=SUPERFICIE)
        for ax, split in zip(axes[0], splits):
            for m in modelos:
                s = r[(r["split"] == split) & (r["model"] == m)].sort_values("orden")
                if s.empty:
                    continue
                ax.errorbar(x, s["auc_pr_mean"], yerr=s["auc_pr_std"].fillna(0),
                            color=COLOR_MODELO.get(m, TINTA_2), marker="o", markersize=7,
                            linewidth=2, capsize=3, label=NOMBRE_MODELO.get(m, m),
                            markeredgecolor=SUPERFICIE, markeredgewidth=1.5)
            ax.set_xticks(x, etiquetas, rotation=15)
            estilo(ax, split, "AUC-PR (media ± desv.)" if split == splits[0] else None)
        manijas, nombres = axes[0][0].get_legend_handles_labels()
        fig.legend(manijas, nombres, loc="lower center", ncol=min(len(nombres), 6),
                   frameon=False, fontsize=9, labelcolor=TINTA, bbox_to_anchor=(0.5, -0.02))
        fig.suptitle(f"AUC-PR por estrato de tamaño ({'incendio' if vista == 'evento' else 'tesela'})",
                     color=TINTA, fontsize=13)
        fig.tight_layout(rect=[0, 0.08, 1, 0.95])
        fig.savefig(figdir / f"auc_pr_{vista}.png", dpi=130, facecolor=SUPERFICIE,
                    bbox_inches="tight")
        plt.close(fig)

        # 2) diferencia con la referencia: es la figura que responde la pregunta
        d = dl[(dl["vista"] == vista) & (dl["metrica"] == "auc_pr")]
        if d.empty:
            continue
        fig, axes = plt.subplots(1, len(splits), figsize=(5.2 * len(splits), 4.2),
                                 sharey=True, squeeze=False, facecolor=SUPERFICIE)
        for ax, split in zip(axes[0], splits):
            ax.axhline(0, color=TINTA_2, linewidth=1)
            for m in modelos:
                s = d[(d["split"] == split) & (d["model"] == m)].sort_values("orden")
                if s.empty:
                    continue
                ax.errorbar(x, s["delta"], yerr=s["desv_max"].fillna(0),
                            color=COLOR_MODELO.get(m, TINTA_2), marker="o", markersize=7,
                            linewidth=2, capsize=3, label=NOMBRE_MODELO.get(m, m),
                            markeredgecolor=SUPERFICIE, markeredgewidth=1.5)
            ax.set_xticks(x, etiquetas, rotation=15)
            estilo(ax, split, f"Δ AUC-PR frente a {NOMBRE_MODELO.get(ref, ref)}"
                   if split == splits[0] else None)
        manijas, nombres = axes[0][0].get_legend_handles_labels()
        fig.legend(manijas, nombres, loc="lower center", ncol=min(len(nombres), 6),
                   frameon=False, fontsize=9, labelcolor=TINTA, bbox_to_anchor=(0.5, -0.02))
        fig.suptitle(f"Diferencia con {NOMBRE_MODELO.get(ref, ref)} por estrato "
                     f"({'incendio' if vista == 'evento' else 'tesela'}); > 0 = mejor que "
                     f"{NOMBRE_MODELO.get(ref, ref)}", color=TINTA, fontsize=12)
        fig.tight_layout(rect=[0, 0.08, 1, 0.95])
        fig.savefig(figdir / f"delta_auc_pr_{vista}.png", dpi=130, facecolor=SUPERFICIE,
                    bbox_inches="tight")
        plt.close(fig)
    print(f"Figuras en {figdir}")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corridas", required=True,
                    help="CSV con model, config_id, semilla, run_dir (corridas_finales_*.csv)")
    ap.add_argument("--data-root", default="/content/dataset_teselado")
    ap.add_argument("--inventario", default=None,
                    help="inventario_teselas.csv (def: <data-root>/inventario_teselas.csv)")
    ap.add_argument("--splits", default="val,test")
    ap.add_argument("--salida", required=True)
    ap.add_argument("--ref", default="unet", help="modelo de referencia para las diferencias")
    ap.add_argument("--cortes-evento", default=None,
                    help="cortes en ha del tamaño de incendio, p. ej. 300,800,2500 "
                         "(def: cuartiles de los eventos de val + test)")
    ap.add_argument("--pesos-clay", default=PESOS_CLAY_DEF)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--solo-metricas", action="store_true",
                    help="no infiere: usa solo los histogramas ya guardados")
    args = ap.parse_args()

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)
    corridas = pd.read_csv(args.corridas)
    faltan = {"model", "config_id", "semilla", "run_dir"} - set(corridas.columns)
    if faltan:
        raise SystemExit(f"A {args.corridas} le faltan columnas: {sorted(faltan)}")
    inventario = Path(args.inventario) if args.inventario else \
        Path(args.data_root) / "inventario_teselas.csv"
    if not inventario.exists():
        raise SystemExit(f"Falta {inventario} (sale de inventario_teselas.py; cópialo del Drive)")

    if not args.solo_metricas:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Dispositivo: {device} | corridas: {len(corridas)} | splits: {splits}")
        calcular_histogramas(corridas, splits, args, device)

    cortes = ([float(c) for c in args.cortes_evento.split(",")] if args.cortes_evento else None)
    inv, cortes = estratos(inventario, splits, cortes)
    print(f"\nCortes de tamaño de incendio (ha): {cortes}")
    comp = composicion(inv)
    comp.to_csv(salida / "composicion.csv", index=False)
    print("\nComposición (qué parte del quemado cae en cada estrato):")
    print(comp.pivot_table(index=["vista", "orden", "estrato"], columns="split",
                           values=["n_eventos", "pct_del_quemado"], observed=False).to_string())

    df = metricas_por_estrato(corridas, splits, inv, salida)
    df.to_csv(salida / "metricas_por_estrato.csv", index=False)
    res = resumir(df)
    res.to_csv(salida / "resumen_por_estrato.csv", index=False)
    dl = deltas(res, args.ref)
    dl.to_csv(salida / f"delta_vs_{args.ref}.csv", index=False)

    pd.set_option("display.width", 220)
    for vista in ("evento", "tesela"):
        r = res[res["vista"] == vista]
        print(f"\n=== AUC-PR por estrato ({vista}), media de las semillas ===")
        print(r.pivot_table(index=["split", "orden", "estrato"], columns="model",
                            values="auc_pr_mean", observed=True).round(4).to_string())
        d = dl[(dl["vista"] == vista) & (dl["metrica"] == "auc_pr")]
        if not d.empty:
            print(f"\n--- Δ AUC-PR frente a {args.ref} ({vista}) ---")
            print(d.pivot_table(index=["split", "orden", "estrato"], columns="model",
                                values="delta", observed=True).round(4).to_string())
    graficar(res, dl, args.ref, salida)
    print(f"\nCSV en {salida}")


if __name__ == "__main__":
    main()
