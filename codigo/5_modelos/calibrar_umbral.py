"""
calibrar_umbral.py — Umbral calibrado en validación para corridas YA entrenadas.

train.py calibra el umbral al final de cada corrida, pero las corridas de la
ronda 1 del grid se hicieron antes de que existiera. Este script recarga cada
best.pt, busca en VALIDACIÓN el umbral que maximiza IoU (o F1) y evalúa val y
test a ese umbral, sin re-entrenar. El test no participa en la elección.

Escribe en el resumen.json de cada corrida las mismas claves que train.py
(umbral_val, val_umbral_val, test_umbral_val) y regenera grid_resultados.csv.

OJO: --data-root debe ser el MISMO dataset con el que se entrenó la corrida. El
stats.json (normalización z-score) sale de su train; con otro dataset el modelo
recibe entradas mal normalizadas y las métricas no valen.

Uso (Colab):
    !python calibrar_umbral.py --grid-root /content/runs_grid \
        --data-root /content/dataset_teselado_balanceado --amp
    !python calibrar_umbral.py --run-dir /content/runs_grid/unet/C1 --data-root ...
"""

import json
import argparse
from pathlib import Path

import torch

from dataset import crear_dataloaders
from models import crear_modelo
from train import SegLoss, calibrar_umbral


def calibrar_corrida(run_dir, loaders, device, usar_amp, criterio_umbral, forzar):
    run_dir = Path(run_dir)
    rj = run_dir / "resumen.json"
    with open(rj, encoding="utf-8") as f:
        resumen = json.load(f)
    if "umbral_val" in resumen and not forzar:
        print(f"{run_dir}: ya calibrada (umbral {resumen['umbral_val']}); "
              f"--forzar para rehacer")
        return resumen

    ckpt = torch.load(run_dir / "best.pt", map_location=device)
    modelo = crear_modelo(ckpt["model_name"]).to(device)
    modelo.load_state_dict(ckpt["model_state"])
    # la pérdida solo entra en val_loss, que aquí no se usa
    criterio = SegLoss("dicebce")

    print(f"\n{run_dir}  (epoch {ckpt.get('epoch')})")
    _, val_loader, test_loader = loaders
    calib = calibrar_umbral(modelo, val_loader, test_loader, criterio, device,
                            usar_amp, criterio_umbral)
    resumen.update(calib)
    with open(rj, "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)

    del modelo
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return resumen


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    grupo = ap.add_mutually_exclusive_group(required=True)
    grupo.add_argument("--run-dir", help="una corrida (carpeta con best.pt y resumen.json)")
    grupo.add_argument("--grid-root", help="todas las corridas <grid-root>/<model>/<cfg>/")
    ap.add_argument("--data-root", required=True,
                    help="el MISMO dataset con el que se entrenaron las corridas")
    ap.add_argument("--criterio-umbral", default="iou", choices=["iou", "f1"])
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--forzar", action="store_true",
                    help="recalibrar aunque resumen.json ya tenga umbral_val")
    args = ap.parse_args()

    if args.run_dir:
        corridas = [Path(args.run_dir)]
    else:
        corridas = sorted(p.parent for p in Path(args.grid_root).glob("*/*/best.pt")
                          if (p.parent / "resumen.json").exists())
    if not corridas:
        raise SystemExit("No se encontraron corridas con best.pt y resumen.json")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    usar_amp = args.amp and device.type == "cuda"
    # los loaders se crean una vez: todas las corridas comparten val y test
    loaders = crear_dataloaders(args.data_root, args.batch_size, args.num_workers)

    filas = []
    for rd in corridas:
        r = calibrar_corrida(rd, loaders, device, usar_amp,
                             args.criterio_umbral, args.forzar)
        filas.append((rd, r))

    print("\n" + "=" * 78)
    print(f"{'corrida':<22}{'umbral':>8}{'val IoU@0.5':>13}{'val IoU@t':>11}"
          f"{'val F1@0.5':>12}{'val F1@t':>10}")
    print("-" * 78)
    for rd, r in filas:
        vb, vt = r.get("val_best", {}), r.get("val_umbral_val", {})
        print(f"{rd.parent.name + '/' + rd.name:<22}{r['umbral_val']:>8.3f}"
              f"{vb.get('iou') or float('nan'):>13.4f}{vt.get('iou') or float('nan'):>11.4f}"
              f"{vb.get('f1') or float('nan'):>12.4f}{vt.get('f1') or float('nan'):>10.4f}")
    print("=" * 78)
    print("Solo validación: el test a este umbral queda en resumen.json "
          "(test_umbral_val) para el reporte final.")

    if args.grid_root:
        from grid_search import recolectar_filas, escribir_csv
        destino, _ = escribir_csv(args.grid_root, recolectar_filas(args.grid_root))
        print(f"\nCSV regenerado: {destino}")


if __name__ == "__main__":
    main()
