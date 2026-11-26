"""
bootstrap_eventos.py — Intervalos de confianza por BOOTSTRAP DE EVENTOS para las
métricas de las corridas finales y las diferencias entre modelos.

Pregunta: las 3 semillas solo miden la variación por entrenamiento (inicialización,
orden de los datos). No dicen cuánto cambiarían las métricas si en test hubieran
tocado OTROS incendios. El bootstrap simula "otros tests posibles" remuestreando
los incendios de test.

Método:
- Unidad de remuestreo: el EVENTO (incendio) con todas sus teselas. Las teselas de
  un mismo incendio son vecinas y comparten imagen y cicatriz: no son independientes,
  y remuestrearlas sueltas daría intervalos falsamente estrechos.
- En cada réplica se sortean con reposición tantos eventos como tiene test; un evento
  que sale dos veces cuenta dos veces.
- No se vuelve a inferir: se usan los histogramas de probabilidad por tesela que
  guardó analisis_tamano.py (los mismos 1000 bins de metrics.py). La métrica de un
  conjunto de teselas sale exacta sumando sus histogramas.
- PAREADO: la misma réplica (los mismos eventos) se aplica a todos los modelos y
  semillas, así que las diferencias entre modelos comparan sobre el mismo test simulado.
- Dos variantes por réplica:
    media_semillas   métrica del modelo = media de sus 3 semillas -> incertidumbre
                     por los DATOS de test, dado lo entrenado
    semilla_al_azar  se sortea una semilla por modelo -> suma también la variación
                     por ENTRENAMIENTO
- Intervalo: percentiles 2.5-97.5 de las réplicas. Se reporta además la fracción de
  réplicas en que A > B.

Control: con todos los eventos (sin remuestrear), la media de las semillas debe
reproducir el test AUC-PR de corridas_finales_gfm.csv.

Limitación: remuestrea los eventos de las zonas que tocaron en test; no simula
zonas nuevas. Los eventos de una misma zona se parecen, así que los intervalos
pueden quedar algo optimistas.

Uso (local o Colab, solo CPU):
    python bootstrap_eventos.py \\
        --hist-dir resultados/metricas_modelos/runs/runs_gfm/_resultados/por_tamano/hist \\
        --corridas resultados/metricas_modelos/metricas_fundacionales/corridas_finales_gfm.csv \\
        --salida resultados/metricas_modelos/bootstrap
"""

import sys
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import BINS_DEFECTO                                  # noqa: E402

BINS = BINS_DEFECTO
MODELOS = ["unet", "deeplab", "segformer", "prithvi", "prithvi_cong", "clay", "burnscars",
           "prithvi_meta", "prithvi_cong_meta"]
PARES = [("prithvi", "unet"), ("prithvi_cong", "unet"), ("clay", "unet"),
         ("deeplab", "unet"), ("segformer", "unet"),
         ("clay", "prithvi_cong"), ("prithvi", "prithvi_cong"),
         # zero-shot (si está en el CSV de corridas): una sola "semilla", no se entrena
         ("burnscars", "unet"), ("prithvi", "burnscars"),
         # Prithvi con fecha y ubicación (prithvi_metadatos.ipynb), si está en el CSV
         ("prithvi_meta", "prithvi"), ("prithvi_cong_meta", "prithvi_cong"),
         ("prithvi_meta", "unet")]
METRICAS = ["auc_pr", "iou_umbral"]


# ----------------------------------------------------------------------------
# Métricas vectorizadas sobre réplicas (mismas fórmulas que metrics.py)
# ----------------------------------------------------------------------------

def auc_pr_lote(hp, hn):
    """AUC-PR de cada fila de (R, BINS): auc_desde_histograma en lote."""
    hp, hn = hp.astype(np.float64), hn.astype(np.float64)
    n_pos = hp.sum(1, keepdims=True)
    tp = np.concatenate([np.zeros_like(n_pos), np.cumsum(hp[:, ::-1], 1)], 1)
    fp = np.concatenate([np.zeros_like(n_pos), np.cumsum(hn[:, ::-1], 1)], 1)
    tpr = tp / n_pos
    pred = tp + fp
    prec = np.divide(tp, pred, out=np.ones_like(tp), where=pred > 0)
    prec[:, 0] = prec[:, 1]
    return np.sum((tpr[:, 1:] - tpr[:, :-1]) * (prec[:, 1:] + prec[:, :-1]) / 2, axis=1)


def iou_lote(hp, hn, umbral):
    """IoU de cada fila con prob >= umbral (umbral en borde de bin, como umbral_val)."""
    b = int(round(umbral * BINS))
    tp = hp[:, b:].sum(1).astype(np.float64)
    fp = hn[:, b:].sum(1).astype(np.float64)
    fn = hp.sum(1) - tp
    return tp / (tp + fp + fn + 1e-8)


# ----------------------------------------------------------------------------
# Carga
# ----------------------------------------------------------------------------

def evento_de(nombre):
    """'evento_0063_0_1.tif' -> 'evento_0063' (el id puede tener 4 o 5 dígitos)."""
    return Path(nombre).stem.rsplit("_", 2)[0]


def cargar(hist_dir, corridas, split):
    """{(modelo, config_id): (ev_pos, ev_neg, umbral)} con histogramas sumados por
    evento [E, BINS], y la lista de eventos (mismo orden para todas las corridas)."""
    datos, eventos_ref = {}, None
    for _, f in corridas.iterrows():
        ruta = Path(hist_dir) / f"{f['model']}__{f['config_id']}__{split}.npz"
        if not ruta.exists():
            print(f"[aviso] falta {ruta.name}: se omite")
            continue
        z = np.load(ruta)
        ev = np.array([evento_de(n) for n in z["nombres"]])
        eventos, inv = np.unique(ev, return_inverse=True)
        if eventos_ref is None:
            eventos_ref = eventos
        elif not np.array_equal(eventos, eventos_ref):
            raise SystemExit(f"{ruta.name}: otras teselas que las demás corridas")
        ev_pos = np.zeros((len(eventos), BINS), np.int64)
        ev_neg = np.zeros((len(eventos), BINS), np.int64)
        np.add.at(ev_pos, inv, z["hist_pos"].astype(np.int64))
        np.add.at(ev_neg, inv, z["hist_neg"].astype(np.int64))
        datos[(f["model"], f["config_id"])] = (ev_pos, ev_neg, float(f["umbral_val"]))
    return datos, eventos_ref


# ----------------------------------------------------------------------------
# Bootstrap
# ----------------------------------------------------------------------------

def bootstrap(datos, n_eventos, n_rep, semilla, lote=250):
    """Réplicas por corrida: {(modelo, cid): {"auc_pr": [R], "iou_umbral": [R]}}.
    conteos[r, e] = cuántas veces salió el evento e en la réplica r (la MISMA matriz
    para todas las corridas: bootstrap pareado). La réplica 0 de la salida "completo"
    usa todos los eventos una vez (estimación puntual)."""
    rng = np.random.default_rng(semilla)
    conteos = rng.multinomial(n_eventos, np.full(n_eventos, 1 / n_eventos), size=n_rep)
    out, puntual = {}, {}
    for clave, (ev_pos, ev_neg, umbral) in datos.items():
        aucs, ious = [], []
        for i in range(0, n_rep, lote):              # por lotes: memoria acotada
            c = conteos[i:i + lote].astype(np.float64)
            hp, hn = c @ ev_pos, c @ ev_neg
            aucs.append(auc_pr_lote(hp, hn))
            ious.append(iou_lote(hp, hn, umbral))
        out[clave] = {"auc_pr": np.concatenate(aucs), "iou_umbral": np.concatenate(ious)}
        hp, hn = ev_pos.sum(0, keepdims=True), ev_neg.sum(0, keepdims=True)
        puntual[clave] = {"auc_pr": auc_pr_lote(hp, hn)[0],
                          "iou_umbral": iou_lote(hp, hn, umbral)[0]}
    return out, puntual


def por_modelo(rep, puntual, n_rep, semilla):
    """Réplicas por MODELO en las dos variantes, y la estimación puntual."""
    rng = np.random.default_rng(semilla + 1)
    modelos = sorted({m for m, _ in rep}, key=lambda m: MODELOS.index(m) if m in MODELOS else 99)
    res, pto = {}, {}
    for m in modelos:
        cids = [c for mm, c in rep if mm == m]
        for met in METRICAS:
            mat = np.stack([rep[(m, c)][met] for c in cids])          # [semillas, R]
            res[(m, met, "media_semillas")] = mat.mean(0)
            res[(m, met, "semilla_al_azar")] = mat[rng.integers(0, len(cids), n_rep),
                                                   np.arange(n_rep)]
            pto[(m, met)] = float(np.mean([puntual[(m, c)][met] for c in cids]))
    return modelos, res, pto


def resumen_ic(valores):
    lo, hi = np.percentile(valores, [2.5, 97.5])
    return lo, hi, float(np.std(valores, ddof=1))


def tablas(modelos, res, pto, split):
    filas_m, filas_p = [], []
    for variante in ("media_semillas", "semilla_al_azar"):
        for m in modelos:
            for met in METRICAS:
                lo, hi, ee = resumen_ic(res[(m, met, variante)])
                filas_m.append({"split": split, "variante": variante, "model": m, "metrica": met,
                                "estimacion": pto[(m, met)], "ic95_inf": lo, "ic95_sup": hi,
                                "error_estandar": ee})
        for a, b in PARES:
            if a not in modelos or b not in modelos:
                continue
            for met in METRICAS:
                d = res[(a, met, variante)] - res[(b, met, variante)]
                lo, hi, ee = resumen_ic(d)
                filas_p.append({
                    "split": split, "variante": variante, "par": f"{a} − {b}", "a": a, "b": b,
                    "metrica": met, "delta": pto[(a, met)] - pto[(b, met)],
                    "ic95_inf": lo, "ic95_sup": hi, "error_estandar": ee,
                    "p_a_mayor": float(np.mean(d > 0)),
                    "lectura": (f"{a} mejor" if lo > 0 else f"{b} mejor" if hi < 0
                                else "no concluyente (el IC cruza 0)")})
    return pd.DataFrame(filas_m), pd.DataFrame(filas_p)


# ----------------------------------------------------------------------------
# Figura: diferencias con su IC (forest plot)
# ----------------------------------------------------------------------------

# Grupos de pares en figuras separadas: las diferencias del zero-shot (~0.3) aplastarían
# a las de la comparación principal (~0.01-0.04) si compartieran eje.
GRUPOS_FIGURA = {
    "diferencias": ("Diferencias entre modelos",
                    [pr for pr in PARES if "burnscars" not in pr
                     and not any(m.endswith("_meta") for m in pr)]),
    "zeroshot": ("Zero-shot: Prithvi BurnScars sin entrenar", [pr for pr in PARES if "burnscars" in pr]),
    "metadatos": ("Prithvi con fecha y ubicación",
                  [pr for pr in PARES if any(m.endswith("_meta") for m in pr)]),
}


def graficar(pares, salida, variante="media_semillas", grupo="diferencias"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from curvas import COLOR_MODELO, NOMBRE_MODELO, SUPERFICIE, TINTA, TINTA_2, REJILLA

    titulo, lista = GRUPOS_FIGURA[grupo]
    nombres = {f"{a} − {b}" for a, b in lista}
    p = pares[(pares["variante"] == variante) & (pares["metrica"] == "auc_pr")
              & pares["par"].isin(nombres)]
    if p.empty:
        return None
    splits = [s for s in ("test", "val") if s in set(p["split"])]
    etiquetas = [f"{NOMBRE_MODELO.get(a, a)} − {NOMBRE_MODELO.get(b, b)}" for a, b in lista
                 if f"{a} − {b}" in set(p["par"])]
    alto = 1.4 + 0.45 * len(etiquetas)
    fig, axes = plt.subplots(1, len(splits), figsize=(6.2 * len(splits), alto), sharey=True,
                             squeeze=False, facecolor=SUPERFICIE)
    for ax, split in zip(axes[0], splits):
        s = p[p["split"] == split].set_index("par")
        for y, (a, b) in enumerate([(a, b) for a, b in lista if f"{a} − {b}" in s.index]):
            r = s.loc[f"{a} − {b}"]
            color = COLOR_MODELO.get(a, TINTA_2)
            ax.plot([r["ic95_inf"], r["ic95_sup"]], [y, y], color=color, linewidth=2.5,
                    solid_capstyle="round")
            ax.plot(r["delta"], y, "o", color=color, markersize=8,
                    markeredgecolor=SUPERFICIE, markeredgewidth=1.5)
            ax.text(r["ic95_sup"], y + 0.22, f"{r['delta']:+.3f}", color=TINTA_2,
                    fontsize=8, ha="right")
        ax.axvline(0, color=TINTA_2, linewidth=1)
        ax.set_yticks(range(len(etiquetas)), etiquetas)
        ax.set_title(split, color=TINTA, fontsize=11, pad=8)
        ax.set_xlabel("Δ AUC-PR (IC 95 %, bootstrap por eventos)", color=TINTA_2, fontsize=9)
        ax.set_facecolor(SUPERFICIE)
        ax.tick_params(colors=TINTA_2, labelsize=8)
        ax.grid(color=REJILLA, linewidth=0.6, axis="x")
        ax.set_axisbelow(True)
        for lado in ("top", "right"):
            ax.spines[lado].set_visible(False)
        for lado in ("left", "bottom"):
            ax.spines[lado].set_color(REJILLA)
    axes[0][0].invert_yaxis()     # eje y compartido: invertir una sola vez (primer par arriba)
    fig.suptitle(f"{titulo}: IC del 95 % (si no cruza 0, la diferencia es robusta)",
                 color=TINTA, fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    destino = Path(salida) / f"bootstrap_{grupo}_{variante}.png"
    fig.savefig(destino, dpi=130, facecolor=SUPERFICIE, bbox_inches="tight")
    plt.close(fig)
    return destino


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hist-dir", default=None, help="carpeta hist/ de analisis_tamano.py")
    ap.add_argument("--corridas", default=None,
                    help="CSV con model, config_id, umbral_val, test_auc_pr (corridas_finales_gfm.csv)")
    ap.add_argument("--salida", required=True)
    ap.add_argument("--splits", default="test,val")
    ap.add_argument("--replicas", type=int, default=2000)
    ap.add_argument("--semilla", type=int, default=2026)
    ap.add_argument("--solo-figuras", action="store_true",
                    help="rehace las figuras desde <salida>/bootstrap_pares.csv, sin remuestrear")
    args = ap.parse_args()

    if args.solo_figuras:
        pares_df = pd.read_csv(Path(args.salida) / "bootstrap_pares.csv")
        figs = [graficar(pares_df, args.salida, v, g) for v in ("media_semillas", "semilla_al_azar")
                for g in GRUPOS_FIGURA]
        print("Figuras:", ", ".join(f.name for f in figs if f))
        return
    if not args.hist_dir or not args.corridas:
        raise SystemExit("--hist-dir y --corridas son obligatorios (salvo con --solo-figuras)")

    corridas = pd.read_csv(args.corridas)
    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)
    todas_m, todas_p, control = [], [], []
    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        datos, eventos = cargar(args.hist_dir, corridas, split)
        print(f"\n[{split}] {len(datos)} corridas, {len(eventos)} eventos, "
              f"{args.replicas} réplicas")
        rep, puntual = bootstrap(datos, len(eventos), args.replicas, args.semilla)
        modelos, res, pto = por_modelo(rep, puntual, args.replicas, args.semilla)
        m, p = tablas(modelos, res, pto, split)
        todas_m.append(m)
        todas_p.append(p)
        ref = "test_auc_pr" if split == "test" else "val_auc_pr"
        for mod in modelos:
            esperado = corridas.loc[corridas["model"] == mod, ref].mean()
            control.append({"split": split, "model": mod, "auc_pr_bootstrap_completo":
                            round(pto[(mod, "auc_pr")], 4), "auc_pr_corridas": round(esperado, 4)})
        np.savez_compressed(salida / f"replicas_{split}.npz",
                            **{f"{k[0]}__{k[1]}__{k[2]}": v for k, v in res.items()})

    modelos_df, pares_df = pd.concat(todas_m), pd.concat(todas_p)
    control_df = pd.DataFrame(control)
    control_df["diferencia"] = (control_df["auc_pr_bootstrap_completo"]
                                - control_df["auc_pr_corridas"]).round(4)
    modelos_df.round(5).to_csv(salida / "bootstrap_modelos.csv", index=False)
    pares_df.round(5).to_csv(salida / "bootstrap_pares.csv", index=False)
    control_df.to_csv(salida / "control.csv", index=False)
    figs = [f for f in (graficar(pares_df, salida, v, g)
                        for v in ("media_semillas", "semilla_al_azar") for g in GRUPOS_FIGURA) if f]

    pd.set_option("display.width", 220)
    print("\nControl (sin remuestrear debe reproducir las corridas; val difiere un poco porque "
          "val_auc_pr de las corridas es el del epoch elegido durante el entrenamiento):")
    print(control_df.to_string(index=False))
    for variante in ("media_semillas", "semilla_al_azar"):
        p = pares_df[(pares_df["variante"] == variante) & (pares_df["metrica"] == "auc_pr")]
        print(f"\n=== Diferencias en AUC-PR, variante {variante} ===")
        print(p[["split", "par", "delta", "ic95_inf", "ic95_sup", "p_a_mayor", "lectura"]]
              .round(4).to_string(index=False))
    print("\nArchivos en", salida, "|", ", ".join(f.name for f in figs))


if __name__ == "__main__":
    main()
