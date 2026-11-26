"""
zeroshot_burnscars.py — Evaluación ZERO-SHOT de Prithvi-EO-2.0-300M-BurnScars sobre
nuestro val y test: el modelo de IBM/NASA ya ajustado para cicatrices de incendio en
EE. UU., aplicado tal cual, SIN entrenar con nuestros datos.

Pregunta: ¿un modelo de cicatrices entrenado en EE. UU. funciona en Colombia? Mide el
cambio de dominio (ecosistemas, sensores/fechas y criterio de etiquetado distintos).
No es un competidor en igualdad: no vio ninguna de nuestras etiquetas, pero sí miles
de etiquetas de incendios de otro país.

Mismo protocolo de MEDICIÓN que los demás modelos (se importa de train.py):
- métricas de metrics.SegMetrics (AUC-PR principal, IoU, F1, precisión, recall);
- test a 0.5, que equivale al argmax del modelo (zero-shot puro);
- umbral calibrado en val (máx. IoU) y aplicado a test. Esto ya usa nuestras
  etiquetas de val: es una adaptación mínima (un solo número) y se reporta aparte.
El AUC-PR no depende del umbral.

Salida: <out-root>/burnscars/zeroshot/{best.pt, resumen.json}, con el formato de las
demás corridas. best.pt NO trae pesos propios (el modelo no se entrena): solo
model_name y la ruta de los pesos oficiales, para que cargar_corrida.py, predecir.py
y analisis_tamano.py lo reconstruyan como a cualquier otra corrida.

Uso (Colab, GPU):
    python zeroshot_burnscars.py --data-root /content/dataset_teselado \\
        --out-root /content/runs_gfm --mirror-dir <Drive>/runs_gfm \\
        --pesos <Drive>/pesos/Prithvi_EO_V2_300M_BurnScars.pt
"""

import sys
import json
import time
import shutil
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

_AQUI = Path(__file__).resolve().parent
for _d in (_AQUI, _AQUI.parent):
    if (_d / "train.py").exists() and str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

from train import SegLoss, evaluar, calibrar_umbral, _num                 # noqa: E402
from metrics import formatear                                           # noqa: E402
from grid_search import espejar                                         # noqa: E402
from train_gfm import DatasetGFM, PROTOCOLO                             # noqa: E402
from modelo_prithvi import contar_parametros, BANDAS_PRITHVI            # noqa: E402
import modelo_burnscars as mb                                           # noqa: E402

MODELO, RUN_ID = "burnscars", "zeroshot"


def preparar_pesos(destino):
    """Ruta de los pesos oficiales. Con `destino` (p. ej. en el Drive), los descarga una
    sola vez de Hugging Face y los copia ahí; sin destino, usa la caché de HF."""
    if not destino:
        return mb.ruta_pesos()
    destino = Path(destino)
    if not destino.exists():
        origen = mb.ruta_pesos()
        destino.parent.mkdir(parents=True, exist_ok=True)
        print(f"Copiando los pesos oficiales a {destino} (1.3 GB, una sola vez)")
        shutil.copy2(origen, destino)
    return str(destino)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default="/content/dataset_teselado")
    ap.add_argument("--out-root", default="/content/runs_gfm")
    ap.add_argument("--mirror-dir", default=None)
    ap.add_argument("--pesos", default=None,
                    help="dónde guardar/leer Prithvi_EO_V2_300M_BurnScars.pt (def: caché de HF)")
    ap.add_argument("--norm", default="preentrenamiento", choices=["preentrenamiento", "dataset"],
                    help="preentrenamiento = la del dataset HLS Burn Scars (la que espera el modelo)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--amp", dest="amp", action="store_true", default=True)
    ap.add_argument("--no-amp", dest="amp", action="store_false")
    ap.add_argument("--forzar", action="store_true", help="repite aunque ya exista resumen.json")
    args = ap.parse_args()

    out_dir = Path(args.out_root) / MODELO / RUN_ID
    espejo = Path(args.mirror_dir) / MODELO / RUN_ID if args.mirror_dir else None
    for d in (out_dir, espejo):
        if d and (d / "resumen.json").exists() and not args.forzar:
            print(f"Ya evaluado: {d / 'resumen.json'} (usa --forzar para repetir)")
            if d != out_dir:
                shutil.copytree(d, out_dir, dirs_exist_ok=True)
            return
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    usar_amp = args.amp and device.type == "cuda"
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(f"Dispositivo: {device} ({gpu}) | AMP: {usar_amp}")
    t0 = time.time()

    pesos = preparar_pesos(args.pesos)
    modelo = mb.crear_burnscars(pesos).to(device).eval()
    total_p, _ = contar_parametros(modelo)

    comun = dict(batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                 pin_memory=True)
    val_loader = DataLoader(DatasetGFM(args.data_root, "val", args.norm, modelo=MODELO), **comun)
    test_loader = DataLoader(DatasetGFM(args.data_root, "test", args.norm, modelo=MODELO), **comun)
    print(f"Teselas -> val={len(val_loader.dataset)}  test={len(test_loader.dataset)} "
          f"| sin entrenamiento (zero-shot)")

    # la pérdida solo se reporta (no se entrena): la misma de las demás corridas
    criterio = SegLoss(PROTOCOLO["loss"], w_dice=PROTOCOLO["w_dice"],
                       dice_modo=PROTOCOLO["dice_modo"])
    val_loss, val_met = evaluar(modelo, val_loader, criterio, device, usar_amp)
    test_loss, test_met = evaluar(modelo, test_loader, criterio, device, usar_amp)
    print(f"VAL  @0.5 (argmax): {formatear(val_met)}")
    print(f"TEST @0.5 (argmax): {formatear(test_met)}")
    calib = calibrar_umbral(modelo, val_loader, test_loader, criterio, device, usar_amp,
                            PROTOCOLO.get("criterio_umbral", "iou"))
    print(f"TEST @{calib['umbral_val']} (umbral de val): IoU={calib['test_umbral_val']['iou']}"
          f"  F1={calib['test_umbral_val']['f1']}")

    resumen = {
        "model": MODELO,
        "config": {
            "zero_shot": True, "pesos": mb.HF_REPO, "backbone": "prithvi_eo_v2_300",
            "decoder": "UNetDecoder [512, 256, 128, 64]", "salida": "2 clases -> logit z1 - z0",
            "bandas": BANDAS_PRITHVI, "norm": args.norm, "n_train": 0, "semilla": None,
            "batch_size": args.batch_size, "amp": usar_amp, "params_M": round(total_p / 1e6, 2),
            "params_entrenables_M": 0.0,
        },
        "best_epoch": 0,
        "val_iou_best": _num(val_met["iou"]),
        "val_best": {k: _num(v) for k, v in val_met.items()},
        "val_loss": _num(val_loss),
        "test": {k: _num(v) for k, v in test_met.items()},
        "test_loss": _num(test_loss),
        **calib,
        "duracion_min": round((time.time() - t0) / 60, 1),
        "gpu": gpu,
        "config_id": RUN_ID,
    }
    with open(out_dir / "resumen.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)
    # marcador para cargar_corrida.py: sin pesos propios, solo de dónde salen los oficiales
    torch.save({"model_name": MODELO, "pesos": args.pesos, "norm": args.norm, "epoch": 0},
               out_dir / "best.pt")
    if espejo:
        espejar(out_dir, Path(args.mirror_dir), Path(args.out_root))
    print(f"\nResultados en {out_dir}  (resumen.json, best.pt marcador)")


if __name__ == "__main__":
    main()
