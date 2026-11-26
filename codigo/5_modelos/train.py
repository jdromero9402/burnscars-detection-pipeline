"""
train.py — Entrena UNO de los tres modelos (unet | deeplab | segformer).

El MISMO script entrena los tres cambiando solo --model. Todo lo demás
(optimizer, scheduler, pérdida, épocas, batch, augmentaciones, semilla) es
idéntico entre modelos -> comparación justa (principio de equidad).

Pérdida: Dice + BCEWithLogits por defecto (robusta a desbalance de píxeles);
alternativas con --loss.
Métrica de selección del mejor epoch: IoU de validación (o AUC-PR con --seleccion).
Métrica principal de comparación: AUC-PR (ver metrics.py).
Al final se calibra el umbral de binarización en VALIDACIÓN y se reporta test
también a ese umbral (además de a 0.5).
Optimización de memoria: AMP (mixed precision) activable, clave en GPUs chicas.

Uso típico (en Colab):
    !python train.py --model unet      --data-root /content/dataset_teselado --epochs 60 --batch-size 16 --amp
    !python train.py --model deeplab   --data-root /content/dataset_teselado --epochs 60 --batch-size 16 --amp
    !python train.py --model segformer --data-root /content/dataset_teselado --epochs 60 --batch-size 16 --amp

Flags opcionales de ajuste (con sus defaults reproducen la corrida base):
    --w-dice 0.5          peso de Dice en la pérdida (BCE recibe 1 - w_dice)
    --warmup-epochs 0     épocas de warmup lineal del LR antes del cosine
    --loss dicebce        dicebce | focaldice | lovasz
    --dice-modo imagen    Dice por tesela (imagen) o por lote
    --seleccion iou       métrica de val para elegir el mejor epoch (iou | auc_pr)
    --muestreo uniforme   uniforme | ponderado (sobremuestrea negativas y
                          cicatrices pequeñas; necesita inventario_teselas.csv)
    --excluir-train RUTA  teselas de train a no cargar (franja de separación
                          con val/test, de franja_separacion.py)
    --incluir-train RUTA  solo estas teselas de train (subconjunto few-shot)
    --pasos-min-epoca 0   pasos mínimos por época (few-shot; 0 = época normal)

Salidas (en --out-dir, por defecto ./runs/<model>/):
    best.pt              pesos del mejor epoch (mayor IoU val)
    history.csv          métricas por época (train/val)
    resumen.json         config + mejor resultado + métricas de test

Este módulo se puede importar: grid_search.py reutiliza construir_parser() y
ejecutar_entrenamiento() para correr muchas configuraciones en un mismo proceso.
"""

import os
import csv
import json
import math
import time
import random
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from dataset import crear_dataloaders
from metrics import SegMetrics, formatear
from models import crear_modelo, contar_parametros


# ----------------------------------------------------------------------------
# Reproducibilidad
# ----------------------------------------------------------------------------

def fijar_semilla(semilla):
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    torch.cuda.manual_seed_all(semilla)


# ----------------------------------------------------------------------------
# Pérdidas
# ----------------------------------------------------------------------------
# Todas combinan un término de REGIÓN (Dice o Lovász, mide solape) con uno de
# PÍXEL (BCE o focal, calibra probabilidades). --w-dice pesa el de región y el
# de píxel recibe 1 - w_dice, sea cual sea la combinación elegida con --loss.

def dice_suave(logits, target, modo="imagen"):
    """1 - soft Dice. modo="imagen": un Dice por tesela y luego la media (el
    comportamiento original). modo="lote": un solo Dice sumando todo el lote.

    Por imagen, una tesela sin quemado aporta 1 - 1/(Σprob+1) y una con pocos
    píxeles quemados da un Dice muy ruidoso; por lote esas teselas pesan según
    sus píxeles, no una tesela = un voto."""
    prob = torch.sigmoid(logits)
    dims = (2, 3) if modo == "imagen" else (0, 1, 2, 3)
    num = 2 * (prob * target).sum(dim=dims) + 1.0
    den = prob.sum(dim=dims) + target.sum(dim=dims) + 1.0
    return 1 - (num / den).mean()


def focal_bce(logits, target, gamma=2.0):
    """BCE focal (Lin et al. 2017) sin alpha: (1 - p_t)^gamma reduce el peso de
    los píxeles fáciles (el fondo bien clasificado, que es casi todo) y concentra
    el gradiente en bordes y cicatrices pequeñas."""
    bce = nn.functional.binary_cross_entropy_with_logits(
        logits, target, reduction="none")
    p_t = torch.exp(-bce)                       # prob asignada a la clase real
    return ((1 - p_t) ** gamma * bce).mean()


def _lovasz_grad(gt_ordenado):
    """Gradiente de la extensión de Lovász del Jaccard (Berman et al. 2018)."""
    p = gt_ordenado.numel()
    gts = gt_ordenado.sum()
    interseccion = gts - gt_ordenado.cumsum(0)
    union = gts + (1 - gt_ordenado).cumsum(0)
    jaccard = 1.0 - interseccion / union
    if p > 1:
        jaccard[1:p] = jaccard[1:p] - jaccard[0:-1]
    return jaccard


def lovasz_hinge(logits, target):
    """Lovász-hinge por imagen: sustituto convexo de 1 - IoU, optimiza el IoU
    directamente. Implementación de referencia de los autores, en torch puro."""
    perdidas = []
    for lg, tg in zip(logits.float(), target.float()):
        lg, tg = lg.reshape(-1), tg.reshape(-1)
        signos = 2.0 * tg - 1.0
        errores = 1.0 - lg * signos
        errores_ord, perm = torch.sort(errores, descending=True)
        grad = _lovasz_grad(tg[perm])
        perdidas.append(torch.dot(nn.functional.relu(errores_ord), grad))
    return torch.stack(perdidas).mean()


class SegLoss(nn.Module):
    """--loss dicebce   : Dice + BCE (la de siempre; default)
       --loss focaldice : Dice + focal
       --loss lovasz    : Lovász-hinge + BCE
    """

    def __init__(self, tipo="dicebce", w_dice=0.5, dice_modo="imagen"):
        super().__init__()
        if tipo not in PERDIDAS:
            raise ValueError(f"--loss '{tipo}' no reconocida: {PERDIDAS}")
        self.tipo = tipo
        self.w_region = w_dice
        self.w_pixel = 1.0 - w_dice
        self.dice_modo = dice_modo

    def forward(self, logits, target):
        if self.tipo == "lovasz":
            region = lovasz_hinge(logits, target)
        else:
            region = dice_suave(logits, target, self.dice_modo)
        if self.tipo == "focaldice":
            pixel = focal_bce(logits, target)
        else:
            pixel = nn.functional.binary_cross_entropy_with_logits(logits, target)
        return self.w_region * region + self.w_pixel * pixel


PERDIDAS = ("dicebce", "focaldice", "lovasz")


# ----------------------------------------------------------------------------
# Scheduler: warmup lineal opcional + CosineAnnealing
# ----------------------------------------------------------------------------

def crear_scheduler(optim, epochs, warmup_epochs):
    """Con warmup_epochs=0 devuelve el CosineAnnealingLR de siempre.

    Con warmup>0 encadena LinearLR (subida desde casi 0 hasta lr) y luego el
    cosine sobre las épocas restantes. El warmup estabiliza el arranque de los
    transformers (SegFormer entrenado desde cero es sensible al LR inicial),
    por eso las configs S3/S4 del grid lo usan.
    """
    if warmup_epochs <= 0:
        return torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epochs)

    # start_factor debe ser > 0, así que se arranca en lr/100 en vez de 0 exacto.
    warmup = torch.optim.lr_scheduler.LinearLR(
        optim, start_factor=0.01, end_factor=1.0, total_iters=warmup_epochs)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optim, T_max=max(1, epochs - warmup_epochs))
    return torch.optim.lr_scheduler.SequentialLR(
        optim, schedulers=[warmup, cosine], milestones=[warmup_epochs])


# ----------------------------------------------------------------------------
# Épocas
# ----------------------------------------------------------------------------

def entrenar_epoca(modelo, loader, criterio, optim, device, scaler, usar_amp):
    modelo.train()
    total = 0.0
    for img, msk in loader:
        img = img.to(device, non_blocking=True)
        msk = msk.to(device, non_blocking=True)
        optim.zero_grad(set_to_none=True)
        if usar_amp:
            with torch.cuda.amp.autocast():
                logits = modelo(img)
                loss = criterio(logits, msk)
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
        else:
            logits = modelo(img)
            loss = criterio(logits, msk)
            loss.backward()
            optim.step()
        total += loss.item() * img.size(0)
    return total / len(loader.dataset)


@torch.no_grad()
def evaluar(modelo, loader, criterio, device, usar_amp, umbral=0.5,
            devolver_acumulador=False):
    """Pérdida media y métricas. Con devolver_acumulador=True devuelve también
    el SegMetrics, para sacar el umbral óptimo de su histograma."""
    modelo.eval()
    met = SegMetrics(threshold=umbral)
    total = 0.0
    for img, msk in loader:
        img = img.to(device, non_blocking=True)
        msk = msk.to(device, non_blocking=True)
        if usar_amp:
            with torch.cuda.amp.autocast():
                logits = modelo(img)
                loss = criterio(logits, msk)
        else:
            logits = modelo(img)
            loss = criterio(logits, msk)
        total += loss.item() * img.size(0)
        # .float(): en AMP los logits vienen en fp16 y la sigmoid del
        # histograma de AUC necesita precisión completa.
        met.update(logits.float(), msk)
    if devolver_acumulador:
        return total / len(loader.dataset), met.compute(), met
    return total / len(loader.dataset), met.compute()


def _num(v):
    """Redondea para JSON; nan/inf -> None (JSON no admite NaN estándar)."""
    return round(float(v), 4) if v is not None and math.isfinite(v) else None


# ----------------------------------------------------------------------------
# Entrenamiento completo (reutilizable desde grid_search.py)
# ----------------------------------------------------------------------------

def _valor_seleccion(met, seleccion):
    """Métrica de val con la que se elige el mejor epoch. Un nan (AUC no
    definido) cuenta como -inf para que nunca gane la comparación."""
    v = met["auc_pr"] if seleccion == "auc_pr" else met["iou"]
    return v if v is not None and math.isfinite(v) else float("-inf")


def calibrar_umbral(modelo, val_loader, test_loader, criterio, device, usar_amp,
                    criterio_umbral="iou"):
    """Umbral óptimo elegido en VALIDACIÓN y aplicado tal cual a test.

    Se recorre val con el modelo ya cargado, se busca en su histograma el umbral
    que maximiza IoU (o F1) y se evalúa test a ese umbral. El test no participa
    en la elección: si participara, sus métricas quedarían sesgadas hacia arriba.

    Lo usan train.py (al final de cada corrida) y calibrar_umbral.py (para
    corridas viejas que no lo tienen).
    """
    _, _, acum_val = evaluar(modelo, val_loader, criterio, device, usar_amp,
                             devolver_acumulador=True)
    umbral, _ = acum_val.umbral_optimo(criterio_umbral)
    _, val_t = evaluar(modelo, val_loader, criterio, device, usar_amp, umbral=umbral)
    _, test_t = evaluar(modelo, test_loader, criterio, device, usar_amp, umbral=umbral)
    print(f"Umbral calibrado en val (max {criterio_umbral}): {umbral:.3f}")
    print(f"  VAL  @{umbral:.3f}: {formatear(val_t)}")
    return {
        "umbral_val": round(umbral, 4),
        "criterio_umbral": criterio_umbral,
        "val_umbral_val": {k: _num(v) for k, v in val_t.items()},
        # se guarda para el reporte final; no se usa para decidir nada
        "test_umbral_val": {k: _num(v) for k, v in test_t.items()},
    }


def ejecutar_entrenamiento(args):
    """Entrena una configuración y devuelve el dict `resumen` (ya guardado)."""
    fijar_semilla(args.semilla)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    usar_amp = args.amp and device.type == "cuda"
    print(f"Dispositivo: {device}  | AMP: {usar_amp}")
    # costo computacional, medido igual que en prithvi/train_gfm.py: segundos por época
    # (entrenamiento + validación) y memoria pico de la GPU durante las épocas
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    if device.type == "cuda":
        print(f"GPU: {gpu}")
        torch.cuda.reset_peak_memory_stats()   # grid_search encadena corridas

    out_dir = Path(args.out_dir) if args.out_dir else Path("runs") / args.model
    out_dir.mkdir(parents=True, exist_ok=True)

    # datos
    train_loader, val_loader, test_loader = crear_dataloaders(
        args.data_root, args.batch_size, args.num_workers,
        muestreo=args.muestreo, inventario=args.inventario,
        semilla=args.semilla, excluir_train=args.excluir_train,
        incluir_train=getattr(args, "incluir_train", None),
        pasos_min_epoca=getattr(args, "pasos_min_epoca", 0))
    n_train = len(train_loader.dataset)
    n_excluidas = getattr(train_loader.dataset, "n_excluidas", 0)

    # modelo
    modelo = crear_modelo(args.model).to(device)
    total_p, entren_p = contar_parametros(modelo)
    print(f"Modelo: {args.model}  | parámetros: {total_p/1e6:.2f}M")

    w_dice = args.w_dice
    criterio = SegLoss(args.loss, w_dice=w_dice, dice_modo=args.dice_modo)
    print(f"Pérdida: {args.loss} (w_region={w_dice}, dice={args.dice_modo})  "
          f"| selección del epoch: val {args.seleccion}")
    optim = torch.optim.AdamW(modelo.parameters(), lr=args.lr,
                              weight_decay=args.weight_decay)
    scheduler = crear_scheduler(optim, args.epochs, args.warmup_epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=usar_amp)

    # logging
    hist_path = out_dir / "history.csv"
    with open(hist_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(
            ["epoch", "train_loss", "val_loss", "val_iou", "val_f1",
             "val_precision", "val_recall", "val_auc_pr", "val_auc_roc", "lr"])

    mejor_valor = float("-inf")
    mejor_epoch = -1
    mejor_val = {}
    sin_mejora = 0
    seg_epocas = []
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        t_ep = time.time()
        tr_loss = entrenar_epoca(modelo, train_loader, criterio, optim,
                                 device, scaler, usar_amp)
        val_loss, val_met = evaluar(modelo, val_loader, criterio, device, usar_amp)
        lr_actual = optim.param_groups[0]["lr"]   # el lr usado en ESTA época
        scheduler.step()
        seg_epocas.append(time.time() - t_ep)

        with open(hist_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                [epoch, f"{tr_loss:.5f}", f"{val_loss:.5f}",
                 f"{val_met['iou']:.5f}", f"{val_met['f1']:.5f}",
                 f"{val_met['precision']:.5f}", f"{val_met['recall']:.5f}",
                 f"{val_met['auc_pr']:.5f}", f"{val_met['auc_roc']:.5f}",
                 f"{lr_actual:.2e}"])

        marca = ""
        valor = _valor_seleccion(val_met, args.seleccion)
        # epoch 1 siempre se guarda: así existe best.pt aunque la métrica sea nan
        if valor > mejor_valor or mejor_epoch < 0:
            mejor_valor = valor
            mejor_epoch = epoch
            mejor_val = dict(val_met)
            sin_mejora = 0
            torch.save({"model_state": modelo.state_dict(),
                        "model_name": args.model,
                        "epoch": epoch,
                        "seleccion": args.seleccion,
                        "val_iou": val_met["iou"],
                        "val_auc_pr": val_met["auc_pr"]}, out_dir / "best.pt")
            marca = "  <- mejor (guardado)"
        else:
            sin_mejora += 1

        print(f"[{epoch:3d}/{args.epochs}] "
              f"train_loss={tr_loss:.4f}  val_loss={val_loss:.4f}  "
              f"{formatear(val_met)}{marca}")

        if sin_mejora >= args.patience:
            print(f"Early stopping en epoch {epoch} "
                  f"(sin mejora en {args.patience} épocas).")
            break

    # memoria pico de las épocas, antes de la evaluación final (como en train_gfm.py)
    vram = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else None

    # evaluación final con el mejor modelo: test a 0.5 y umbral calibrado en val
    ckpt = torch.load(out_dir / "best.pt", map_location=device)
    modelo.load_state_dict(ckpt["model_state"])
    test_loss, test_met = evaluar(modelo, test_loader, criterio, device, usar_amp)
    calib = calibrar_umbral(modelo, val_loader, test_loader, criterio, device,
                            usar_amp, args.criterio_umbral)
    dur_min = (time.time() - t0) / 60

    print("\n" + "=" * 60)
    print(f"MEJOR MODELO ({args.model}): epoch {mejor_epoch}  "
          f"val_IoU={mejor_val.get('iou', float('nan')):.4f}  "
          f"val_AUC-PR={mejor_val.get('auc_pr', float('nan')):.4f}")
    print(f"TEST @0.5: {formatear(test_met)}")
    print(f"Duración: {dur_min:.1f} min")
    print("=" * 60)

    resumen = {
        "model": args.model,
        "config": {
            "epochs": args.epochs, "batch_size": args.batch_size,
            "lr": args.lr, "weight_decay": args.weight_decay,
            "w_dice": w_dice, "w_bce": round(1.0 - w_dice, 4),
            "warmup_epochs": args.warmup_epochs,
            "loss": {"dicebce": "Dice+BCE", "focaldice": "Dice+Focal",
                     "lovasz": "Lovasz+BCE"}[args.loss],
            "dice_modo": args.dice_modo,
            "seleccion": args.seleccion,
            "muestreo": args.muestreo,
            # franja de separación: con qué train se entrenó exactamente
            "excluir_train": (Path(args.excluir_train).name
                              if args.excluir_train else None),
            "n_train": n_train, "n_train_excluidas": n_excluidas,
            # few-shot (fewshot.py): subconjunto de train y época mínima
            "incluir_train": (Path(args.incluir_train).name
                              if getattr(args, "incluir_train", None) else None),
            "pasos_min_epoca": getattr(args, "pasos_min_epoca", 0),
            "optimizer": "AdamW",
            "scheduler": ("LinearWarmup+CosineAnnealingLR"
                          if args.warmup_epochs > 0 else "CosineAnnealingLR"),
            "patience": args.patience, "semilla": args.semilla,
            "amp": usar_amp, "params_M": round(total_p / 1e6, 2),
        },
        "best_epoch": mejor_epoch,
        # se mantiene el nombre aunque la selección sea por AUC-PR: es el IoU
        # de val en el epoch guardado
        "val_iou_best": _num(mejor_val.get("iou")),
        "val_best": {k: _num(v) for k, v in mejor_val.items()},
        "test": {k: _num(v) for k, v in test_met.items()},
        "test_loss": _num(test_loss),
        **calib,
        "duracion_min": round(dur_min, 1),
        # costo: solo se comparan corridas en la misma GPU
        "seg_por_epoca": round(float(np.mean(seg_epocas)), 1) if seg_epocas else None,
        "vram_pico_gb": round(vram, 2) if vram else None,
        "gpu": gpu,
    }
    if getattr(args, "config_id", None):
        resumen["config_id"] = args.config_id
    with open(out_dir / "resumen.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)
    print(f"Resultados en {out_dir}/  (best.pt, history.csv, resumen.json)")

    # liberar VRAM: grid_search encadena muchas corridas en el mismo proceso
    del modelo, optim, scaler, train_loader, val_loader, test_loader
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return resumen


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

def construir_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["unet", "deeplab", "segformer"])
    ap.add_argument("--data-root", default="/content/dataset_teselado")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--w-dice", type=float, default=0.5,
                    help="peso de Dice en la pérdida; BCE recibe 1 - w_dice")
    ap.add_argument("--warmup-epochs", type=int, default=0,
                    help="épocas de warmup lineal del LR antes del cosine (0 = sin warmup)")
    ap.add_argument("--loss", default="dicebce", choices=PERDIDAS,
                    help="dicebce (def) | focaldice | lovasz; --w-dice pesa el "
                         "término de región (Dice o Lovász)")
    ap.add_argument("--dice-modo", default="imagen", choices=["imagen", "lote"],
                    help="Dice por tesela (def) o un solo Dice por lote")
    ap.add_argument("--seleccion", default="iou", choices=["iou", "auc_pr"],
                    help="métrica de VAL con la que se elige el mejor epoch")
    ap.add_argument("--criterio-umbral", default="iou", choices=["iou", "f1"],
                    help="qué maximiza el umbral calibrado en val al final")
    ap.add_argument("--muestreo", default="uniforme", choices=["uniforme", "ponderado"],
                    help="ponderado: WeightedRandomSampler con inventario_teselas.csv")
    ap.add_argument("--inventario", default=None,
                    help="inventario_teselas.csv para --muestreo ponderado "
                         "(def: <data-root>/inventario_teselas.csv)")
    ap.add_argument("--excluir-train", default=None,
                    help="lista de teselas de TRAIN a no cargar (excluir_train_franja.csv "
                         "de franja_separacion.py); val y test no cambian")
    ap.add_argument("--incluir-train", default=None,
                    help="lista de las ÚNICAS teselas de train que se cargan (subconjunto "
                         "few-shot de fewshot_subconjuntos.py); se aplica después de --excluir-train")
    ap.add_argument("--pasos-min-epoca", type=int, default=0,
                    help="pasos mínimos por época: con pocos datos se repite el train sin "
                         "reemplazo hasta completarlos (0 = época normal)")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--patience", type=int, default=12,
                    help="early stopping: épocas sin mejora en IoU val")
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--amp", action="store_true", help="mixed precision (recomendado en GPU)")
    return ap


def main():
    args = construir_parser().parse_args()
    if not 0.0 <= args.w_dice <= 1.0:
        raise SystemExit("--w-dice debe estar entre 0 y 1")
    ejecutar_entrenamiento(args)


if __name__ == "__main__":
    main()
