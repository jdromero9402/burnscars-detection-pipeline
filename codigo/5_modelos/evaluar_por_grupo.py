"""
evaluar_por_grupo.py — Métricas de test separadas en teselas limpias y contaminadas.

Usa la etiqueta por tesela de clasificar_fuga.py (fuga_teselas.csv) para
responder si los modelos rinden mejor donde comparten terreno, temporada o
cicatriz con train. El test NO cambia: son las mismas teselas, los mismos
modelos y los mismos umbrales. Solo se acumulan las métricas por grupo.

Por cada corrida y cada definición (cicatriz, principal, territorio) calcula
las métricas de tres grupos: completo, limpia y contaminada. Son métricas a
nivel de dataset, igual que en train.py:
  - AUC-PR y AUC-ROC (sin umbral)
  - IoU, F1, precisión y recall a 0.5 y al umbral calibrado en val (umbral_val
    del resumen.json de la corrida)
Agrega también el tamaño de cada grupo (teselas, px quemados y prevalencia),
porque la línea base del AUC-PR es la prevalencia y los grupos no la comparten.

Control: el grupo "completo" tiene que reproducir el test del resumen.json de
la corrida. Si no lo reproduce, el orden de las teselas o el data-root no son
los del entrenamiento y el script avisa.

Uso (Colab):
    !python evaluar_por_grupo.py --data-root /content/dataset_teselado \
        --grupos /content/dataset_teselado/fuga_teselas.csv \
        --runs /content/runs_grid_r2/unet/G3 /content/runs_grid_r2/deeplab/G3 ... \
        --salida /content/runs/fuga_por_grupo.csv --amp
"""

import json
import math
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from dataset import BurnedAreaDataset
from metrics import SegMetrics
from models import crear_modelo

DEFINICIONES = ["cicatriz", "principal", "territorio"]
COLUMNAS = ["run_dir", "model", "config_id", "semilla", "definicion", "grupo",
            "n_teselas", "px_quemados", "prevalencia",
            "auc_pr", "auc_roc", "iou_05", "f1_05", "precision_05", "recall_05",
            "umbral_val", "iou_umbral", "f1_umbral"]


def leer_grupos(ruta, nombres, split):
    """{definicion: arreglo bool (contaminada) alineado con `nombres`}."""
    g = pd.read_csv(ruta)
    g = g[g["split"] == split].set_index("nombre")
    faltan = [n for n in nombres if n not in g.index]
    if faltan:
        raise SystemExit(f"{len(faltan)} teselas de {split} no están en {ruta} "
                         f"(ej. {faltan[0]}). ¿fuga_teselas.csv de otro dataset?")
    out = {}
    for d in DEFINICIONES:
        col = f"contaminada_{d}"
        if col not in g.columns:
            raise SystemExit(f"{ruta} no trae la columna {col}: regenera con clasificar_fuga.py")
        out[d] = g.loc[nombres, col].to_numpy().astype(bool)
    return out


def grupos_de(contaminadas):
    """[(definicion, grupo, máscara)] incluyendo el test completo."""
    n = len(next(iter(contaminadas.values())))
    out = [("completo", "completo", np.ones(n, dtype=bool))]
    for d, c in contaminadas.items():
        out += [(d, "limpia", ~c), (d, "contaminada", c)]
    return out


@torch.no_grad()
def evaluar_corrida(run_dir, ds, contaminadas, device, usar_amp, batch_size, num_workers):
    run_dir = Path(run_dir)
    with open(run_dir / "resumen.json", encoding="utf-8") as f:
        resumen = json.load(f)
    umbral = resumen.get("umbral_val") or 0.5
    ckpt = torch.load(run_dir / "best.pt", map_location=device)
    modelo = crear_modelo(ckpt["model_name"]).to(device)
    modelo.load_state_dict(ckpt["model_state"])
    modelo.eval()

    grupos = grupos_de(contaminadas)
    acum = {(d, g): (SegMetrics(0.5), SegMetrics(umbral)) for d, g, _ in grupos}
    conteo = {(d, g): [0, 0, 0] for d, g, _ in grupos}      # teselas, px quemados, px totales

    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True)
    k0 = 0
    for img, msk in loader:
        img = img.to(device, non_blocking=True)
        msk = msk.to(device, non_blocking=True)
        if usar_amp:
            with torch.cuda.amp.autocast():
                logits = modelo(img)
        else:
            logits = modelo(img)
        logits = logits.float()
        k1 = k0 + img.size(0)
        for d, g, mascara in grupos:
            sel = torch.from_numpy(mascara[k0:k1]).to(device)
            if not sel.any():
                continue
            lg, mk = logits[sel], msk[sel]
            for met in acum[(d, g)]:
                met.update(lg, mk)
            c = conteo[(d, g)]
            c[0] += int(sel.sum())
            c[1] += int((mk >= 0.5).sum())
            c[2] += mk.numel()
        k0 = k1

    cfg = resumen.get("config", {})
    filas = []
    for d, g, _ in grupos:
        m05, mt = (a.compute() for a in acum[(d, g)])
        n, pq, pt = conteo[(d, g)]
        filas.append({
            "run_dir": str(run_dir), "model": resumen.get("model", ckpt["model_name"]),
            "config_id": resumen.get("config_id", run_dir.name),
            "semilla": cfg.get("semilla"), "definicion": d, "grupo": g,
            "n_teselas": n, "px_quemados": pq,
            "prevalencia": pq / pt if pt else float("nan"),
            "auc_pr": m05["auc_pr"], "auc_roc": m05["auc_roc"],
            "iou_05": m05["iou"], "f1_05": m05["f1"],
            "precision_05": m05["precision"], "recall_05": m05["recall"],
            "umbral_val": umbral, "iou_umbral": mt["iou"], "f1_umbral": mt["f1"],
        })

    # control: el grupo completo debe reproducir el test del entrenamiento
    completo = filas[0]
    ref = resumen.get("test", {})
    for clave, col in (("auc_pr", "auc_pr"), ("iou", "iou_05")):
        r = ref.get(clave)
        if r is not None and math.isfinite(completo[col]) and abs(completo[col] - r) > 0.002:
            print(f"  [AVISO] {run_dir}: {clave} completo={completo[col]:.4f} vs "
                  f"resumen.json={r:.4f}. ¿data-root o stats.json distintos al entrenamiento?")

    del modelo
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return filas


def resumir(df):
    """Media y desviación entre semillas por modelo, definición y grupo."""
    clave = ["model", "definicion", "grupo"]
    g = df.groupby(clave)
    tab = g[["auc_pr", "iou_05", "iou_umbral"]].agg(["mean", "std"])
    tab.columns = [f"{a}_{b}" for a, b in tab.columns]
    tab["n_teselas"] = g["n_teselas"].first()
    tab["prevalencia"] = g["prevalencia"].first()
    return tab.reset_index()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--runs", nargs="+", required=True, help="carpetas con best.pt y resumen.json")
    ap.add_argument("--data-root", required=True,
                    help="el MISMO dataset del entrenamiento (su stats.json normaliza)")
    ap.add_argument("--grupos", required=True, help="fuga_teselas.csv de clasificar_fuga.py")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--salida", required=True, help="CSV de salida (una fila por corrida y grupo)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--amp", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    usar_amp = args.amp and device.type == "cuda"
    ds = BurnedAreaDataset(args.data_root, args.split, augment=False)
    contaminadas = leer_grupos(args.grupos, ds.nombres, args.split)
    print(f"{args.split}: {len(ds)} teselas | contaminadas: "
          + "  ".join(f"{d}={int(c.sum())}" for d, c in contaminadas.items()))

    filas = []
    for rd in args.runs:
        print(f"\n{rd}")
        filas += evaluar_corrida(rd, ds, contaminadas, device, usar_amp,
                                 args.batch_size, args.num_workers)
        Path(args.salida).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(filas, columns=COLUMNAS).to_csv(args.salida, index=False)

    df = pd.DataFrame(filas, columns=COLUMNAS)
    pd.set_option("display.width", 200)
    print("\n" + resumir(df).round(4).to_string(index=False))
    print(f"\nCSV: {args.salida}")


if __name__ == "__main__":
    main()
