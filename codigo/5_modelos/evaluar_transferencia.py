"""
evaluar_transferencia.py — Transferencia Vichada → Valle del Cauca: las corridas finales,
entrenadas solo con Vichada, evaluadas SIN reentrenar en un test del Valle.

Pregunta de la tesis: ¿el modelo fundacional generaliza mejor que el tradicional a una
región que no vio? Se mide de dos formas:
  1. la caída de cada modelo: métrica en el Valle − métrica en el test de Vichada;
  2. la diferencia de diferencias de cada par (A, B):
         (A − B en el Valle) − (A − B en Vichada)
     Si es > 0, A pierde menos que B al cambiar de región.

Protocolo (sin adaptación):
- Mismos pesos y mismo umbral elegido en el val de VICHADA (umbral_val del CSV de
  corridas). No se usa ninguna etiqueta del Valle para decidir nada.
- Los tradicionales normalizan con el stats.json de Vichada (hay que copiarlo al
  data_root del Valle); los GFM, con las constantes de su preentrenamiento.

Cómo leerlo:
- El AUC-PR tiene como línea base la prevalencia (fracción de píxeles quemados), y la
  del Valle es distinta a la de Vichada. La caída absoluta de un modelo mezcla la
  transferencia con ese cambio de línea base. Por eso se reportan también el AUC-ROC
  (no depende de la prevalencia) y el AUC-PR / prevalencia. La diferencia de
  diferencias entre modelos no tiene ese problema: los dos modelos ven la misma
  prevalencia en cada región.
- Estratos de cobertura (cobertura_eventos.csv): "cultivo" es sobre todo quema de
  caña, un fenómeno distinto al fuego de sabana; "otra" es lo más parecido a Vichada.

No vuelve a inferir: usa los histogramas por tesela de analisis_tamano.py, los de
Vichada (ya existen) y los del Valle (analisis_tamano.py --splits test sobre el
data_root del Valle). Corre en CPU en un par de minutos.

Bootstrap: el de bootstrap_eventos.py (remuestreo de EVENTOS, pareado entre modelos
dentro de cada región). Las dos regiones son muestras independientes, así que la
réplica r de la caída es (réplica r del Valle) − (réplica r de Vichada).

Salidas en --salida:
  metricas_por_corrida.csv     una fila por corrida x región x estrato
  resumen_transferencia.csv    media ± desv. entre semillas por modelo, región y estrato
  caida_por_modelo.csv         Valle − Vichada por modelo, con IC 95 % bootstrap
  diferencia_de_diferencias.csv  por par, con IC 95 % bootstrap
  pares_valle.csv              A − B dentro del Valle (todos y por estrato), con IC
  control.csv                  Vichada sin remuestrear vs test_auc_pr del CSV

Uso (local, CPU):
    python codigo/5_modelos/evaluar_transferencia.py \\
        --corridas resultados/metricas_modelos/metricas_fundacionales/corridas_finales_gfm.csv \\
        --hist-vichada resultados/metricas_modelos/runs/runs_gfm/_resultados/por_tamano/hist \\
        --hist-valle resultados/metricas_modelos/transferencia_valle/por_tamano/hist \\
        --cobertura datos/procesados/eventos/5.0_3.0_3/valle/cobertura_eventos.csv \\
        --salida resultados/metricas_modelos/transferencia_valle
"""

import sys
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bootstrap_eventos import (cargar, bootstrap, por_modelo, tablas, resumen_ic,   # noqa: E402
                               PARES, METRICAS, MODELOS, BINS)
from metrics import auc_desde_histograma                                          # noqa: E402

TODOS = "todos"


def id_evento(nombre_evento):
    """'evento_0063' -> 63."""
    return int(str(nombre_evento).rsplit("_", 1)[1])


def metricas_punto(hp, hn, umbral):
    """Métricas exactas de un grupo de teselas (mismas fórmulas que metrics.py)."""
    hp, hn = hp.astype(np.float64), hn.astype(np.float64)
    n_pos, n_tot = hp.sum(), hp.sum() + hn.sum()
    auc_pr, auc_roc, _ = auc_desde_histograma(hp, hn)
    eps = 1e-8

    def en(t):
        b = int(round(t * BINS))
        tp, fp = hp[b:].sum(), hn[b:].sum()
        fn = n_pos - tp
        p, r = tp / (tp + fp + eps), tp / (tp + fn + eps)
        return tp / (tp + fp + fn + eps), p, r

    iou_u, p_u, r_u = en(umbral)
    prev = n_pos / n_tot if n_tot else float("nan")
    return {"prevalencia": prev, "auc_pr": auc_pr, "auc_roc": auc_roc,
            "auc_pr_sobre_prev": auc_pr / prev if prev else float("nan"),
            "iou_umbral": iou_u, "precision_umbral": p_u, "recall_umbral": r_u,
            "iou_05": en(0.5)[0]}


def subconjunto(datos, sel):
    """Los mismos datos, solo con los eventos marcados en `sel` (bool [E])."""
    return {k: (p[sel], n[sel], u) for k, (p, n, u) in datos.items()}


def metricas_por_corrida(datos, corridas, region, estrato, n_eventos):
    filas = []
    sem = corridas.set_index(["model", "config_id"])["semilla"]
    for (m, cid), (ev_pos, ev_neg, umbral) in datos.items():
        filas.append({"region": region, "estrato": estrato, "model": m, "config_id": cid,
                      "semilla": sem.get((m, cid)), "n_eventos": n_eventos,
                      "umbral_val_vichada": umbral,
                      **metricas_punto(ev_pos.sum(0), ev_neg.sum(0), umbral)})
    return filas


def caidas(res_va, res_vi, pto_va, pto_vi, modelos):
    filas = []
    for variante in ("media_semillas", "semilla_al_azar"):
        for m in modelos:
            for met in METRICAS:
                d = res_va[(m, met, variante)] - res_vi[(m, met, variante)]
                lo, hi, ee = resumen_ic(d)
                filas.append({"variante": variante, "model": m, "metrica": met,
                              "vichada": pto_vi[(m, met)], "valle": pto_va[(m, met)],
                              "caida": pto_va[(m, met)] - pto_vi[(m, met)],
                              "retencion": pto_va[(m, met)] / pto_vi[(m, met)],
                              "ic95_inf": lo, "ic95_sup": hi, "error_estandar": ee})
    return pd.DataFrame(filas)


def dif_de_dif(res_va, res_vi, pto_va, pto_vi, modelos):
    filas = []
    for variante in ("media_semillas", "semilla_al_azar"):
        for a, b in PARES:
            if a not in modelos or b not in modelos:
                continue
            for met in METRICAS:
                d_va = res_va[(a, met, variante)] - res_va[(b, met, variante)]
                d_vi = res_vi[(a, met, variante)] - res_vi[(b, met, variante)]
                dd = d_va - d_vi
                lo, hi, ee = resumen_ic(dd)
                pva = pto_va[(a, met)] - pto_va[(b, met)]
                pvi = pto_vi[(a, met)] - pto_vi[(b, met)]
                filas.append({
                    "variante": variante, "par": f"{a} − {b}", "a": a, "b": b, "metrica": met,
                    "delta_vichada": pvi, "delta_valle": pva, "dif_de_dif": pva - pvi,
                    "ic95_inf": lo, "ic95_sup": hi, "error_estandar": ee,
                    "p_a_cae_menos": float(np.mean(dd > 0)),
                    "lectura": (f"{a} transfiere mejor" if lo > 0 else
                                f"{b} transfiere mejor" if hi < 0 else
                                "no concluyente (el IC cruza 0)")})
    return pd.DataFrame(filas)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corridas", required=True,
                    help="CSV con model, config_id, semilla, umbral_val, test_auc_pr "
                         "(corridas_finales_gfm.csv)")
    ap.add_argument("--hist-vichada", required=True, help="hist/ de analisis_tamano.py en Vichada")
    ap.add_argument("--hist-valle", required=True, help="hist/ de analisis_tamano.py en el Valle")
    ap.add_argument("--cobertura", default=None, help="cobertura_eventos.csv del Valle")
    ap.add_argument("--salida", required=True)
    ap.add_argument("--replicas", type=int, default=2000)
    ap.add_argument("--semilla", type=int, default=2026)
    args = ap.parse_args()

    corridas = pd.read_csv(args.corridas)
    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)

    # --- carga: histogramas sumados por evento, test de cada región ---
    vi, ev_vi = cargar(args.hist_vichada, corridas, "test")
    va, ev_va = cargar(args.hist_valle, corridas, "test")
    comunes = sorted(set(vi) & set(va))
    if not comunes:
        raise SystemExit("No hay corridas con histogramas en las dos regiones.")
    solo = sorted((set(vi) | set(va)) - set(comunes))
    if solo:
        print(f"[aviso] corridas con histograma en una sola región (se omiten): {solo}")
    vi = {k: vi[k] for k in comunes}
    va = {k: va[k] for k in comunes}
    print(f"Corridas: {len(comunes)} | eventos de test: Vichada {len(ev_vi)}, Valle {len(ev_va)}")

    # --- estratos de cobertura del Valle ---
    estratos = {TODOS: np.ones(len(ev_va), bool)}
    if args.cobertura:
        cob = pd.read_csv(args.cobertura).set_index("evento_id")["estrato_cobertura"]
        etiqueta = np.array([cob.get(id_evento(e), "sin_dato") for e in ev_va])
        faltan = int((etiqueta == "sin_dato").sum())
        if faltan:
            print(f"[aviso] {faltan} eventos del Valle sin cobertura: solo cuentan en '{TODOS}'")
        for est in sorted(set(etiqueta) - {"sin_dato"}):
            estratos[est] = etiqueta == est
    for est, sel in estratos.items():
        print(f"  Valle {est}: {int(sel.sum())} eventos")

    # --- métricas puntuales por corrida ---
    filas = metricas_por_corrida(vi, corridas, "vichada", TODOS, len(ev_vi))
    for est, sel in estratos.items():
        filas += metricas_por_corrida(subconjunto(va, sel), corridas, "valle", est, int(sel.sum()))
    por_corrida = pd.DataFrame(filas)
    por_corrida.round(5).to_csv(salida / "metricas_por_corrida.csv", index=False)

    cols = ["auc_pr", "auc_roc", "auc_pr_sobre_prev", "iou_umbral", "precision_umbral",
            "recall_umbral", "iou_05"]
    g = por_corrida.groupby(["region", "estrato", "model"])
    resumen = g[cols].agg(["mean", "std"])
    resumen.columns = [f"{m}_{a}" for m, a in resumen.columns]
    resumen = resumen.join(g[["n_eventos", "prevalencia"]].first())
    resumen["semillas"] = g.size()
    resumen = resumen.reset_index()
    resumen["orden"] = resumen["model"].map(lambda m: MODELOS.index(m) if m in MODELOS else 99)
    resumen = resumen.sort_values(["region", "estrato", "orden"]).drop(columns="orden")
    resumen.round(4).to_csv(salida / "resumen_transferencia.csv", index=False)

    # --- bootstrap por eventos, independiente en cada región ---
    rep_vi, pto_vi = bootstrap(vi, len(ev_vi), args.replicas, args.semilla)
    modelos, res_vi, pmod_vi = por_modelo(rep_vi, pto_vi, args.replicas, args.semilla)
    rep_va, pto_va = bootstrap(va, len(ev_va), args.replicas, args.semilla + 100)
    _, res_va, pmod_va = por_modelo(rep_va, pto_va, args.replicas, args.semilla + 100)

    control = pd.DataFrame([{
        "model": m, "auc_pr_sin_remuestrear": round(pmod_vi[(m, "auc_pr")], 4),
        "test_auc_pr_corridas": round(corridas.loc[corridas["model"] == m, "test_auc_pr"].mean(), 4)}
        for m in modelos])
    control["diferencia"] = (control["auc_pr_sin_remuestrear"]
                             - control["test_auc_pr_corridas"]).round(4)
    control.to_csv(salida / "control.csv", index=False)

    cd = caidas(res_va, res_vi, pmod_va, pmod_vi, modelos)
    cd.round(5).to_csv(salida / "caida_por_modelo.csv", index=False)
    dd = dif_de_dif(res_va, res_vi, pmod_va, pmod_vi, modelos)
    dd.round(5).to_csv(salida / "diferencia_de_diferencias.csv", index=False)

    # --- pares dentro del Valle, en todos los eventos y por estrato ---
    pares = []
    for k, (est, sel) in enumerate(estratos.items()):
        sub = subconjunto(va, sel)
        r, p = bootstrap(sub, int(sel.sum()), args.replicas, args.semilla + 200 + k)
        mods, rs, ps = por_modelo(r, p, args.replicas, args.semilla + 200 + k)
        pares.append(tablas(mods, rs, ps, f"valle_{est}")[1])
    pares = pd.concat(pares, ignore_index=True)
    pares.round(5).to_csv(salida / "pares_valle.csv", index=False)

    # --- consola ---
    pd.set_option("display.width", 220)
    print("\nControl (Vichada sin remuestrear debe reproducir test_auc_pr):")
    print(control.to_string(index=False))
    print("\n=== AUC-PR y AUC-ROC por región y estrato (media de las semillas) ===")
    print(resumen.pivot_table(index="model", columns=["region", "estrato"],
                              values="auc_pr_mean", sort=False).round(3).to_string())
    print(resumen.pivot_table(index="model", columns=["region", "estrato"],
                              values="auc_roc_mean", sort=False).round(3).to_string())
    print("\nPrevalencia:", resumen.groupby(["region", "estrato"])["prevalencia"].first()
          .round(4).to_dict())
    c = cd[(cd["variante"] == "media_semillas") & (cd["metrica"] == "auc_pr")]
    print("\n=== Caída Valle − Vichada (AUC-PR, media de semillas) ===")
    print(c[["model", "vichada", "valle", "caida", "retencion", "ic95_inf", "ic95_sup"]]
          .round(4).to_string(index=False))
    if not dd.empty:
        d = dd[(dd["variante"] == "media_semillas") & (dd["metrica"] == "auc_pr")]
        print("\n=== Diferencia de diferencias (AUC-PR): (A − B)Valle − (A − B)Vichada ===")
        print(d[["par", "delta_vichada", "delta_valle", "dif_de_dif", "ic95_inf", "ic95_sup",
                 "lectura"]].round(4).to_string(index=False))
    print("\nArchivos en", salida)


if __name__ == "__main__":
    main()
