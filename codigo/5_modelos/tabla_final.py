"""
tabla_final.py — Tabla final de las corridas G3 x 3 semillas x 3 modelos.

Misma lógica que la celda 13.4 del notebook, empaquetada para reutilizarla con
otro conjunto de corridas (sección 15: re-entrenamiento con franja de separación):

  1. DECIDE con validación: media ± desv. de val AUC-PR por modelo; el mejor
     modelo es el de mayor media, y se dice si su ventaja supera la variación
     entre semillas.
  2. Elige la corrida de cada modelo para exportar predicciones: la semilla con
     mejor val AUC-PR (también por val).
  3. REPORTA el test, una sola vez: media ± desv. a 0.5 y al umbral de val.

Uso:
    from tabla_final import tabla_final
    r = tabla_final([LIMPIO_DIR, LIMPIO_DRIVE], salida_dir=LIMPIO_RES, sufijo="_limpio")
    r["modelo_final"], r["run_final"], r["mejor_run"], r["corridas"]

`finales` puede ser una lista (las mismas corridas para todos los modelos) o un
dict {modelo: [config_id, ...]}, para sumar modelos cuyas corridas se llaman
distinto (Prithvi: FT_5e-5, FT_5e-5_s7, FT_5e-5_s123):
    tabla_final([LIMPIO_DIR, PRITHVI_DIR], modelos=MODELOS + ["prithvi"],
                finales={**{m: FINALES for m in MODELOS}, "prithvi": [...]})
"""

import json
import os

import pandas as pd

FINALES = ["G3", "G3_s7", "G3_s123"]
MODELOS = ["unet", "deeplab", "segformer"]


def cargar_corrida(bases, modelo, cid):
    """(run_dir, resumen) de la primera base que tenga best.pt y resumen.json."""
    for base in bases:
        d = os.path.join(base, modelo, cid)
        rj = os.path.join(d, "resumen.json")
        if os.path.exists(rj) and os.path.exists(os.path.join(d, "best.pt")):
            with open(rj, encoding="utf-8") as f:
                return d, json.load(f)
    return None, None


def corridas_de(finales, modelo):
    """config_id finales de un modelo: lista común o dict por modelo."""
    return finales.get(modelo, []) if isinstance(finales, dict) else finales


def leer_corridas(bases, modelos=MODELOS, finales=FINALES):
    filas = []
    for m in modelos:
        for cid in corridas_de(finales, m):
            d, r = cargar_corrida(bases, m, cid)
            if r is None:
                print(f"[falta] {m}/{cid}")
                continue
            c = r.get("config", {})
            vb, vu = r["val_best"], r.get("val_umbral_val") or {}
            t, tu = r["test"], r.get("test_umbral_val") or {}
            filas.append({
                "model": m, "config_id": cid, "semilla": c.get("semilla"),
                "run_dir": d, "params_M": c.get("params_M"), "n_train": c.get("n_train"),
                "best_epoch": r["best_epoch"], "duracion_min": r["duracion_min"],
                "val_auc_pr": vb["auc_pr"], "val_iou": vb["iou"],
                "umbral_val": r.get("umbral_val"), "val_iou_umbral": vu.get("iou"),
                "test_auc_pr": t["auc_pr"], "test_auc_roc": t["auc_roc"],
                "test_iou": t["iou"], "test_f1": t["f1"],
                "test_precision": t["precision"], "test_recall": t["recall"],
                "test_iou_umbral": tu.get("iou"), "test_f1_umbral": tu.get("f1"),
            })
    return pd.DataFrame(filas)


def media_desv(fin, cols):
    """media ± desv. entre semillas (n-1: tres semillas son una muestra)."""
    g = fin.groupby("model")
    out = pd.DataFrame({"semillas": g.size()})
    for c in cols:
        mu, sd = g[c].mean(), g[c].std(ddof=1)
        out[c] = [f"{mu[m]:.4f} ± {sd[m]:.4f}" if pd.notna(sd[m]) else f"{mu[m]:.4f}"
                  for m in out.index]
    return out


def tabla_final(bases, salida_dir=None, sufijo="", modelos=MODELOS, finales=FINALES,
                corridas=None):
    """corridas: DataFrame ya leído con leer_corridas() (se ignoran `bases`). Sirve
    para renombrar variantes de un mismo modelo antes de comparar, p. ej. Prithvi
    congelado como "prithvi_cong" junto a Prithvi con fine-tuning completo."""
    pd.set_option("display.width", 220)
    fin = corridas if corridas is not None else leer_corridas(bases, modelos, finales)
    if fin.empty:
        raise SystemExit("No hay corridas finales en " + ", ".join(map(str, bases or [])))

    n_sem = fin.groupby("model").size()
    incompletos = sorted(m for m in modelos
                         if n_sem.get(m, 0) != len(corridas_de(finales, m)))
    if incompletos:
        print(f"[aviso] sin todas sus semillas: {incompletos}. "
              f"La comparación es provisional.")
        print()

    # 1. decisión, solo validación
    print("Corridas (solo val):")
    print(fin.sort_values(["model", "semilla"])[
        ["model", "config_id", "semilla", "n_train", "best_epoch", "val_auc_pr",
         "val_iou", "umbral_val", "val_iou_umbral", "duracion_min"]].to_string(index=False))
    print()
    val_tab = media_desv(fin, ["val_auc_pr", "val_iou", "val_iou_umbral"])
    print("VALIDACIÓN, media ± desv. entre semillas (con esto se elige):")
    print(val_tab.to_string())
    print()
    mu = fin.groupby("model")["val_auc_pr"].mean().sort_values(ascending=False)
    sd = fin.groupby("model")["val_auc_pr"].std(ddof=1).fillna(0.0)
    modelo_final = mu.index[0]
    print(f"Mejor modelo por val AUC-PR medio: {modelo_final} ({mu.iloc[0]:.4f})")
    if len(mu) > 1:
        segundo = mu.index[1]
        dif, ruido = mu.iloc[0] - mu.iloc[1], max(sd[modelo_final], sd[segundo])
        print(f"  ventaja sobre {segundo}: {dif:+.4f}  |  desv. entre semillas: {ruido:.4f}")
        print("  -> la ventaja supera la variación entre semillas" if dif > ruido else
              "  -> la ventaja NO supera la variación entre semillas: reportar como empate")
    print()

    # 2. corrida de cada modelo para las predicciones (también por val)
    mejor_run = {m: fin.loc[fin.loc[fin["model"] == m, "val_auc_pr"].idxmax(), "run_dir"]
                 for m in fin["model"].unique()}
    print("Corrida para exportar predicciones, la semilla con mejor val AUC-PR:")
    for m, d in mejor_run.items():
        print(f"  {m:10s} {d}{'   <- MODELO_FINAL' if m == modelo_final else ''}")
    print()

    # 3. reporte: test, una sola lectura
    test_tab = media_desv(fin, ["test_auc_pr", "test_iou", "test_f1", "test_precision",
                                "test_recall", "test_iou_umbral", "test_f1_umbral"])
    test_tab.insert(1, "params_M", fin.groupby("model")["params_M"].first())
    print("TEST, media ± desv. entre semillas (solo se reporta; @umbral = calibrado en val):")
    print(test_tab.to_string())

    if salida_dir:
        os.makedirs(salida_dir, exist_ok=True)
        fin.to_csv(os.path.join(salida_dir, f"corridas_finales{sufijo}.csv"), index=False)
        pd.concat([val_tab, test_tab.drop(columns="semillas")], axis=1).to_csv(
            os.path.join(salida_dir, f"tabla_final{sufijo}.csv"))
        print()
        print(f"Guardados corridas_finales{sufijo}.csv y tabla_final{sufijo}.csv en {salida_dir}")

    return {"corridas": fin, "modelo_final": modelo_final,
            "run_final": mejor_run[modelo_final], "mejor_run": mejor_run,
            "val": val_tab, "test": test_tab}
