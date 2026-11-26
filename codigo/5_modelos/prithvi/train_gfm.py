"""
train_gfm.py — Modelos fundacionales (Prithvi-EO-2.0 y Clay v1.5) con el PROTOCOLO de
los modelos tradicionales (U-Net, DeepLabV3+ y SegFormer, corridas finales G3 con franja).

Sustituye a la vía TerraTorch/LightningCLI de configs/*.yaml: esa vía tenía otra
pérdida (focal de 2 clases), elegía el epoch por val/loss, no calibraba el
umbral y medía con torchmetrics. Aquí se reutiliza el código de train.py, así
que pérdida, evaluación, selección del epoch, umbral y métricas salen del MISMO
código que los otros tres modelos:

  igual que G3 (se importa de grid_search._G3, no se copia)
    datos       mismas teselas, mismo val/test, train con --excluir-train (franja)
    pérdida     focal + Dice por lote, w_dice 0.5          (train.SegLoss)
    selección   epoch con mayor AUC-PR de val; paciencia 15; máx. 100 épocas
    umbral      calibrado en val (máx. IoU) y aplicado a test (train.calibrar_umbral)
    métricas    SegMetrics por histograma, a nivel de conjunto (metrics.py)
    optimizador AdamW, weight decay 1e-4; batch efectivo 16; AMP
    scheduler   coseno por época (train.crear_scheduler)
    augment.    flips + rot90 (dataset.BurnedAreaDataset)
    semillas    42, 7 y 123; media ± desviación

  igual entre los dos modelos fundacionales
    bandas      las 6 de Prithvi (sin coastal)
    decoder     necks [5,11,17,23] -> UperNet 256 -> cabeza [128,64], 1 logit

  propio de cada modelo (modelo_prithvi.py / modelo_clay.py)
    encoder     Prithvi-EO-2.0-300M-TL (parche 16) | Clay v1.5 large (parche 8)
    normaliz.   la de preentrenamiento de cada uno
    lr          barrido corto decidido por val AUC-PR con la semilla 42

Configuraciones (CONFIGS abajo; --modelo elige el encoder):
    FT_1e-4 ... FT_1e-6               fine-tuning completo (solo Prithvi), con 5
                                      épocas de warmup que protegen los pesos
                                      preentrenados
    CONG_6e-4, CONG_1e-4, CONG_1e-5   encoder CONGELADO: solo se entrenan necks,
                                      UperNet y cabeza (Prithvi y Clay). 6e-4 es el
                                      lr de G3 (decoder desde cero); 1e-5, el que
                                      usaron Kaushik et al. para Clay
Con micro-lote 8 x 2 (fine-tuning completo, si la T4 no aguanta 16) el Dice "por
lote" se calcula sobre el micro-lote. Congelado cabe con 16.
La semilla 42 guarda en <config>/ y las demás en <config>_s<semilla>/, igual que
G3 / G3_s7 / G3_s123.

Reanudación: cada --checkpoint-cada épocas se guarda ultimo.pt (pesos, AdamW,
scheduler, scaler y estado de los generadores aleatorios) y se copia al espejo.
Si Colab se desconecta, relanzar el mismo comando sigue desde ahí. Una corrida
terminada (con resumen.json) se salta, igual que en grid_search.py. Con el encoder
congelado, best.pt y ultimo.pt no guardan el encoder (no cambia).

Uso (Colab, con los .py de 5_modelos y de prithvi/ en la misma carpeta):
    python train_gfm.py --modelo prithvi --humo 10 --excluir-train X   # memoria y tiempo
    python train_gfm.py --modelo prithvi --configs FT_1e-4,FT_5e-5 \
        --data-root /content/dataset_teselado --excluir-train X \
        --out-root /content/runs_gfm --mirror-dir <Drive>/runs_gfm
    python train_gfm.py --modelo clay --configs CONG_6e-4 --pesos-clay <Drive>/pesos/clay.pt ...
    python train_gfm.py --modelo prithvi --configs FT_5e-5 --semillas 7,123 ...

Salidas: <out-root>/<modelo>/<run_id>/{best.pt, history.csv, resumen.json}, con el
mismo formato que train.py (tabla_final.py y curvas.py las leen sin cambios) y
<out-root>/grid_resultados.csv.
"""

import gc
import os
import csv
import sys
import json
import time
import random
import shutil
import argparse
import traceback
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

# train.py & cía. viven en codigo/5_modelos (local) o junto a este archivo (Colab)
_AQUI = Path(__file__).resolve().parent
for _d in (_AQUI, _AQUI.parent):
    if (_d / "train.py").exists() and str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

from train import (SegLoss, evaluar, calibrar_umbral, crear_scheduler,  # noqa: E402
                   fijar_semilla, _valor_seleccion, _num)
from dataset import (BurnedAreaDataset, leer_excluir,                  # noqa: E402
                     sampler_epoca_minima)
from metrics import formatear                                          # noqa: E402
from grid_search import _G3, recolectar_filas, escribir_csv, espejar    # noqa: E402
import modelo_burnscars                                                # noqa: E402
import modelo_clay                                                     # noqa: E402
import modelo_prithvi                                                  # noqa: E402
from modelo_prithvi import (crear_prithvi, contar_parametros,          # noqa: E402
                            estado_guardable, cargar_estado, IDX_BANDAS, BANDAS_PRITHVI,
                            N_META, leer_metadatos)

MODELOS_GFM = ("prithvi", "clay")

# Protocolo de las corridas finales, heredado de G3: si mañana cambia en
# grid_search.py, cambia aquí. lr y warmup se sacan porque son propios de cada modelo.
PROTOCOLO = {k: v for k, v in _G3.items() if k not in ("lr", "warmup_epochs")}
PROTOCOLO.setdefault("muestreo", "uniforme")
PROTOCOLO.setdefault("criterio_umbral", "iou")

CONFIGS = {
    "FT_1e-4":   {"lr": 1e-4, "warmup_epochs": 5, "congelar": False},
    "FT_5e-5":   {"lr": 5e-5, "warmup_epochs": 5, "congelar": False},
    "FT_1e-5":   {"lr": 1e-5, "warmup_epochs": 5, "congelar": False},
    # extensión del barrido (15 oct 2026): en val ganó el lr más bajo (1e-5), así que
    # el óptimo podía estar más abajo; se baja un paso cada vez que gana el extremo
    "FT_5e-6":   {"lr": 5e-6, "warmup_epochs": 5, "congelar": False},
    "FT_1e-6":   {"lr": 1e-6, "warmup_epochs": 5, "congelar": False},
    "CONG_6e-4": {"lr": 6e-4, "warmup_epochs": 0, "congelar": True},
    "CONG_1e-4": {"lr": 1e-4, "warmup_epochs": 0, "congelar": True},
    "CONG_1e-5": {"lr": 1e-5, "warmup_epochs": 0, "congelar": True},
}
# cada barrido va de mayor a menor lr (barrido_val del notebook depende de ese orden)
BARRIDOS = {"FT": ["FT_1e-4", "FT_5e-5", "FT_1e-5", "FT_5e-6", "FT_1e-6"],
            "CONG": ["CONG_6e-4", "CONG_1e-4", "CONG_1e-5"]}
BARRIDO = BARRIDOS["FT"]
# en una T4, Clay solo es viable congelado (784 parches por tesela, 4x los de Prithvi)
CONFIGS_POR_MODELO = {"prithvi": list(CONFIGS), "clay": BARRIDOS["CONG"]}
SEMILLAS_FINALES = [42, 7, 123]


def run_id(cid, semilla):
    """FT_5e-5 (semilla 42), FT_5e-5_s7, FT_5e-5_s123 — como G3 / G3_s7 / G3_s123."""
    return cid if semilla == 42 else f"{cid}_s{semilla}"


# ----------------------------------------------------------------------------
# Datos: el mismo BurnedAreaDataset, con la normalización y las bandas del modelo
# ----------------------------------------------------------------------------

NORMALIZACION = {"prithvi": modelo_prithvi.normalizacion, "clay": modelo_clay.normalizacion,
                 # zero-shot (zeroshot_burnscars.py): solo evaluación, no se entrena
                 "burnscars": modelo_burnscars.normalizacion}


class DatasetGFM(BurnedAreaDataset):
    """BurnedAreaDataset (mismas teselas, misma exclusión, mismas augmentaciones)
    que normaliza con la media/desv. de preentrenamiento del modelo y entrega las
    6 bandas de Prithvi (las mismas para Clay)."""

    def __init__(self, data_root, split, norm, augment=False, excluir=None,
                 modelo="prithvi", incluir=None, metadatos=None):
        """metadatos: {nombre.tif: [anio, dia_anio, c1, c2]} (modelo_prithvi.leer_metadatos).
        Si se da, cada tesela sale con N_META canales constantes más: (6 + 4, H, W)."""
        super().__init__(data_root, split, augment=augment, excluir=excluir, incluir=incluir)
        with open(Path(data_root) / "stats.json", encoding="utf-8") as f:
            media, desv = NORMALIZACION[modelo](norm, json.load(f))
        self.mean = np.array(media, dtype=np.float32).reshape(-1, 1, 1)
        self.std = np.array(desv, dtype=np.float32).reshape(-1, 1, 1)
        self.metadatos = metadatos
        if metadatos is not None:
            faltan = [n for n in self.nombres if n not in metadatos]
            if faltan:
                raise SystemExit(f"{len(faltan)} teselas de {split} sin metadatos "
                                 f"(ej. {faltan[0]}): ¿metadatos_teselas.csv de otro dataset?")

    def __getitem__(self, idx):
        img, msk = super().__getitem__(idx)
        img = img[IDX_BANDAS]
        if self.metadatos is not None:
            # canales constantes: los giros/volteos de la augmentación no los alteran
            m = torch.from_numpy(self.metadatos[self.nombres[idx]])
            img = torch.cat([img, m[:, None, None].expand(N_META, *img.shape[1:])], dim=0)
        return img, msk


DatasetPrithvi = DatasetGFM      # nombre anterior


def crear_loaders(base, micro_batch, humo=0):
    """Como dataset.crear_dataloaders: train barajado con drop_last, val/test en
    orden. Train va en micro-lotes; val/test con el batch del protocolo (16).
    humo=N recorta train a N pasos del optimizador (N x 16 teselas) y val/test
    a 4 lotes."""
    excluir = leer_excluir(base.excluir_train) if base.excluir_train else None
    incluir_train = getattr(base, "incluir_train", None)
    incluir = leer_excluir(incluir_train) if incluir_train else None
    meta = (leer_metadatos(base.metadatos, base.orden_ubicacion)
            if getattr(base, "metadatos", None) else None)
    if meta is not None:
        print(f"Metadatos: {Path(base.metadatos).name} | usa {base.coords} | "
              f"ubicación como {base.orden_ubicacion}")
    ds_train = DatasetGFM(base.data_root, "train", base.norm, augment=True, excluir=excluir,
                          modelo=base.modelo, incluir=incluir, metadatos=meta)
    n_excluidas = ds_train.n_excluidas
    if excluir:
        print(f"Franja de separación: {n_excluidas} teselas de train excluidas "
              f"({Path(base.excluir_train).name})")
    if incluir:
        print(f"Subconjunto de train: {len(ds_train)} teselas ({Path(incluir_train).name})")
    ds_val = DatasetGFM(base.data_root, "val", base.norm, modelo=base.modelo, metadatos=meta)
    ds_test = DatasetGFM(base.data_root, "test", base.norm, modelo=base.modelo, metadatos=meta)
    b_eval = PROTOCOLO["batch_size"]
    if humo:
        ds_train = Subset(ds_train, range(min(len(ds_train), humo * b_eval)))
        ds_val = Subset(ds_val, range(min(len(ds_val), 4 * b_eval)))
        ds_test = Subset(ds_test, range(min(len(ds_test), 4 * b_eval)))
    comun = dict(num_workers=base.num_workers, pin_memory=True)
    # época mínima en pasos del OPTIMIZADOR (lotes de 16), no en micro-lotes
    minimo = sampler_epoca_minima(ds_train, b_eval, getattr(base, "pasos_min_epoca", 0))
    if minimo is not None:
        print(f"Época mínima: {base.pasos_min_epoca} pasos (train de {len(ds_train)} teselas "
              f"repetido sin reemplazo)")
    train_loader = DataLoader(ds_train, batch_size=micro_batch, shuffle=minimo is None,
                              sampler=minimo, drop_last=True, **comun)
    val_loader = DataLoader(ds_val, batch_size=b_eval, shuffle=False, **comun)
    test_loader = DataLoader(ds_test, batch_size=b_eval, shuffle=False, **comun)
    print(f"Teselas -> train={len(ds_train)}  val={len(ds_val)}  test={len(ds_test)}")
    return train_loader, val_loader, test_loader, n_excluidas


# ----------------------------------------------------------------------------
# Época de entrenamiento con acumulación de gradiente
# ----------------------------------------------------------------------------

def entrenar_epoca(modelo, loader, criterio, optim, device, scaler, usar_amp,
                   accum, congelar):
    """train.entrenar_epoca con `accum` micro-lotes por paso del optimizador.
    Se descartan los micro-lotes del final que no completan un paso, para que
    cada paso vea exactamente batch_size teselas (como drop_last en train.py)."""
    modelo.train()
    if congelar:
        modelo.encoder.eval()        # encoder fijo: sin dropout ni estadísticas
    n_usados = (len(loader) // accum) * accum
    total = 0.0
    optim.zero_grad(set_to_none=True)
    for i, (img, msk) in enumerate(loader):
        if i >= n_usados:
            break
        img = img.to(device, non_blocking=True)
        msk = msk.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=usar_amp):
            logits = modelo(img)
            loss = criterio(logits, msk)
        scaler.scale(loss / accum).backward()
        if (i + 1) % accum == 0:
            scaler.step(optim)
            scaler.update()
            optim.zero_grad(set_to_none=True)
        total += loss.item() * img.size(0)
    # mismo denominador que train.py (el dataset completo), para que las curvas
    # de pérdida se lean igual en los cuatro modelos
    return total / len(loader.dataset)


# ----------------------------------------------------------------------------
# Checkpoint de reanudación y espejo
# ----------------------------------------------------------------------------

ARCHIVOS_PARCIALES = ("history.csv", "best.pt", "ultimo.pt")


def _reemplazar(tmp, destino, intentos=5):
    """os.replace con reintentos: el montaje del Drive (y el antivirus en Windows)
    pueden bloquear un archivo recién escrito durante unos segundos."""
    for i in range(intentos):
        try:
            os.replace(tmp, destino)
            return
        except PermissionError:
            if i == intentos - 1:
                raise
            time.sleep(2)


def _copiar_atomico(origen, destino):
    """Copia a destino.tmp y renombra: una desconexión a mitad de la copia no
    deja un ultimo.pt truncado en el Drive."""
    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    tmp = destino.with_name(destino.name + ".tmp")
    shutil.copy2(origen, tmp)
    _reemplazar(tmp, destino)


def espejar_parcial(out_dir, base):
    """Sube al espejo lo necesario para reanudar (no el resumen: no existe aún)."""
    if not base.mirror_dir:
        return
    destino = Path(base.mirror_dir) / out_dir.relative_to(base.out_root)
    try:
        for nombre in ARCHIVOS_PARCIALES:
            if (out_dir / nombre).exists():
                _copiar_atomico(out_dir / nombre, destino / nombre)
    except OSError as e:
        print(f"  [aviso] no se pudo espejar {out_dir}: {e}")


def traer_del_espejo(out_dir, base):
    """Trae del espejo una corrida terminada (devuelve True) o a medias (False)."""
    if not base.mirror_dir:
        return False
    origen = Path(base.mirror_dir) / out_dir.relative_to(base.out_root)
    if (origen / "resumen.json").exists():
        if not (out_dir / "resumen.json").exists():
            shutil.copytree(origen, out_dir, dirs_exist_ok=True)
        return True
    if (origen / "ultimo.pt").exists() and not (out_dir / "ultimo.pt").exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        for nombre in ARCHIVOS_PARCIALES:
            if (origen / nombre).exists():
                shutil.copy2(origen / nombre, out_dir / nombre)
        print(f"Recuperada del espejo una corrida a medias: {origen}")
    return False


def estado_rng():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restaurar_rng(rng):
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if rng.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng["cuda"])


# ----------------------------------------------------------------------------
# Una corrida
# ----------------------------------------------------------------------------

COLUMNAS_HIST = ["epoch", "train_loss", "val_loss", "val_iou", "val_f1",
                 "val_precision", "val_recall", "val_auc_pr", "val_auc_roc", "lr",
                 "seg_epoca"]


def truncar_historial(ruta, hasta_epoch):
    """Al reanudar, quita las épocas posteriores al checkpoint (se van a repetir)."""
    with open(ruta, encoding="utf-8") as f:
        filas = list(csv.reader(f))
    filas = [filas[0]] + [r for r in filas[1:] if r and int(r[0]) <= hasta_epoch]
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(filas)


def config_metadatos(base):
    """Lo que se registra de los metadatos en best.pt y resumen.json (None = sin ellos)."""
    if not getattr(base, "metadatos", None):
        return None
    usar = {c.strip() for c in base.coords.split(",") if c.strip()}
    return {"csv": Path(base.metadatos).name, "ruta": str(base.metadatos),
            "tiempo": "tiempo" in usar, "ubicacion": "ubicacion" in usar,
            "orden_ubicacion": base.orden_ubicacion}


def crear_modelo(base, congelar):
    meta = config_metadatos(base)
    if base.modelo == "clay":
        if meta:
            raise SystemExit("--metadatos solo aplica a Prithvi (variante TL)")
        return modelo_clay.crear_clay(base.pesos_clay, congelar=congelar)
    if meta:
        return crear_prithvi(base.backbone, congelar=congelar, metadatos=True,
                             usar_tiempo=meta["tiempo"], usar_ubicacion=meta["ubicacion"])
    return crear_prithvi(base.backbone, congelar=congelar)


def nombre_encoder(base):
    return "clay_v1.5_large" if base.modelo == "clay" else base.backbone


def entrenar_corrida(cid, semilla, base, humo=0):
    """Entrena una configuración con una semilla y devuelve el resumen (guardado)."""
    cfg = CONFIGS[cid]
    nombre_modelo = base.modelo
    rid = run_id(cid, semilla) if not humo else f"_humo_{cid}"
    out_dir = Path(base.out_root) / nombre_modelo / rid
    if humo and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fijar_semilla(semilla)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    usar_amp = base.amp and device.type == "cuda"
    print(f"Dispositivo: {device}  | AMP: {usar_amp}")
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    if device.type == "cuda":
        print(f"GPU: {gpu}")
        torch.cuda.reset_peak_memory_stats()

    batch = PROTOCOLO["batch_size"]
    micro = base.micro_batch or (batch if cfg["congelar"] else 8)
    if batch % micro:
        raise SystemExit(f"--micro-batch {micro} no divide el batch del protocolo ({batch})")
    accum = batch // micro
    epochs = 1 if humo else PROTOCOLO["epochs"]

    train_loader, val_loader, test_loader, n_excluidas = crear_loaders(
        base, micro, humo)
    n_train = len(train_loader.dataset)

    modelo = crear_modelo(base, cfg["congelar"]).to(device)
    total_p, entren_p = contar_parametros(modelo)
    print(f"Modelo: {nombre_modelo} ({nombre_encoder(base)}{', encoder congelado' if cfg['congelar'] else ''})"
          f"  | parámetros: {total_p/1e6:.2f}M  (entrenables {entren_p/1e6:.2f}M)")

    criterio = SegLoss(PROTOCOLO["loss"], w_dice=PROTOCOLO["w_dice"],
                       dice_modo=PROTOCOLO["dice_modo"])
    print(f"Pérdida: {PROTOCOLO['loss']} (w_region={PROTOCOLO['w_dice']}, "
          f"dice={PROTOCOLO['dice_modo']})  | selección del epoch: val {PROTOCOLO['seleccion']}"
          f"  | lr={cfg['lr']} warmup={cfg['warmup_epochs']}  | batch {micro} x {accum}")
    optim = torch.optim.AdamW([p for p in modelo.parameters() if p.requires_grad],
                              lr=cfg["lr"], weight_decay=PROTOCOLO["weight_decay"])
    scheduler = crear_scheduler(optim, PROTOCOLO["epochs"], cfg["warmup_epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=usar_amp)

    hist_path = out_dir / "history.csv"
    ultimo = out_dir / "ultimo.pt"
    epoch_ini, mejor_valor, mejor_epoch, mejor_val = 0, float("-inf"), -1, {}
    sin_mejora, t_previo, seg_epocas, gpus = 0, 0.0, [], []
    if ultimo.exists() and not humo:
        ck = torch.load(ultimo, map_location="cpu", weights_only=False)
        cargar_estado(modelo, ck["model_state"])
        optim.load_state_dict(ck["optim"])
        scheduler.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        restaurar_rng(ck["rng"])
        epoch_ini, mejor_valor, mejor_epoch = ck["epoch"], ck["mejor_valor"], ck["mejor_epoch"]
        mejor_val, sin_mejora = ck["mejor_val"], ck["sin_mejora"]
        t_previo, seg_epocas = ck["t_acumulado"], ck["seg_epocas"]
        gpus = ck.get("gpus", [])
        truncar_historial(hist_path, epoch_ini)
        print(f"Reanudando desde la época {epoch_ini} (mejor hasta ahora: epoch "
              f"{mejor_epoch}, val AUC-PR {mejor_val.get('auc_pr', float('nan')):.4f})")
        del ck
    else:
        with open(hist_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(COLUMNAS_HIST)

    if gpu not in gpus:
        gpus.append(gpu)

    t0 = time.time()
    for epoch in range(epoch_ini + 1, epochs + 1):
        if sin_mejora >= PROTOCOLO["patience"]:
            break                       # el checkpoint ya traía el early stopping
        t_ep = time.time()
        tr_loss = entrenar_epoca(modelo, train_loader, criterio, optim, device,
                                 scaler, usar_amp, accum, cfg["congelar"])
        val_loss, val_met = evaluar(modelo, val_loader, criterio, device, usar_amp)
        lr_actual = optim.param_groups[0]["lr"]
        scheduler.step()
        seg = time.time() - t_ep
        seg_epocas.append(seg)

        with open(hist_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                [epoch, f"{tr_loss:.5f}", f"{val_loss:.5f}",
                 f"{val_met['iou']:.5f}", f"{val_met['f1']:.5f}",
                 f"{val_met['precision']:.5f}", f"{val_met['recall']:.5f}",
                 f"{val_met['auc_pr']:.5f}", f"{val_met['auc_roc']:.5f}",
                 f"{lr_actual:.2e}", f"{seg:.1f}"])

        # misma regla que train.py: mayor val AUC-PR; el epoch 1 siempre se guarda
        marca = ""
        valor = _valor_seleccion(val_met, PROTOCOLO["seleccion"])
        if valor > mejor_valor or mejor_epoch < 0:
            mejor_valor, mejor_epoch, mejor_val, sin_mejora = valor, epoch, dict(val_met), 0
            torch.save({"model_state": estado_guardable(modelo, cfg["congelar"]),
                        "model_name": nombre_modelo, "backbone": nombre_encoder(base),
                        "bandas": BANDAS_PRITHVI, "norm": base.norm,
                        "metadatos": config_metadatos(base),
                        "congelar": cfg["congelar"], "epoch": epoch,
                        "seleccion": PROTOCOLO["seleccion"],
                        "val_iou": val_met["iou"], "val_auc_pr": val_met["auc_pr"]},
                       out_dir / "best.pt")
            marca = "  <- mejor (guardado)"
        else:
            sin_mejora += 1

        print(f"[{epoch:3d}/{epochs}] train_loss={tr_loss:.4f}  val_loss={val_loss:.4f}  "
              f"{formatear(val_met)}  ({seg/60:.1f} min){marca}", flush=True)

        fin = sin_mejora >= PROTOCOLO["patience"] or epoch == epochs
        if not humo and base.checkpoint_cada and (epoch % base.checkpoint_cada == 0) and not fin:
            torch.save({"epoch": epoch,
                        "model_state": estado_guardable(modelo, cfg["congelar"], fp16=False),
                        "optim": optim.state_dict(), "scheduler": scheduler.state_dict(),
                        "scaler": scaler.state_dict(), "rng": estado_rng(),
                        "mejor_valor": mejor_valor, "mejor_epoch": mejor_epoch,
                        "mejor_val": mejor_val, "sin_mejora": sin_mejora,
                        "t_acumulado": t_previo + time.time() - t0,
                        "seg_epocas": seg_epocas, "gpus": gpus}, out_dir / "ultimo.tmp")
            _reemplazar(out_dir / "ultimo.tmp", ultimo)
            espejar_parcial(out_dir, base)
            print(f"  checkpoint de reanudación (época {epoch}) guardado y espejado")

        if sin_mejora >= PROTOCOLO["patience"]:
            print(f"Early stopping en epoch {epoch} "
                  f"(sin mejora en {PROTOCOLO['patience']} épocas).")
            break

    vram = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else None
    if humo:
        shutil.rmtree(out_dir, ignore_errors=True)       # best.pt de prueba (~0.6 GB)
        return reporte_humo(train_loader, accum, seg_epocas, vram, base, micro)

    # evaluación final con el mejor modelo: test a 0.5 y umbral calibrado en val
    ck = torch.load(out_dir / "best.pt", map_location=device)
    cargar_estado(modelo, ck["model_state"])
    test_loss, test_met = evaluar(modelo, test_loader, criterio, device, usar_amp)
    calib = calibrar_umbral(modelo, val_loader, test_loader, criterio, device,
                            usar_amp, PROTOCOLO["criterio_umbral"])
    dur_min = (t_previo + time.time() - t0) / 60

    print("\n" + "=" * 60)
    print(f"MEJOR MODELO ({nombre_modelo} {rid}): epoch {mejor_epoch}  "
          f"val_IoU={mejor_val.get('iou', float('nan')):.4f}  "
          f"val_AUC-PR={mejor_val.get('auc_pr', float('nan')):.4f}")
    print(f"TEST @0.5: {formatear(test_met)}")
    print(f"Duración: {dur_min:.1f} min")
    print("=" * 60)

    # mismas claves que train.py (las leen grid_search, tabla_final y curvas)
    # más las propias de los modelos fundacionales al final de "config"
    resumen = {
        "model": nombre_modelo,
        "config": {
            "epochs": PROTOCOLO["epochs"], "batch_size": batch,
            "lr": cfg["lr"], "weight_decay": PROTOCOLO["weight_decay"],
            "w_dice": PROTOCOLO["w_dice"], "w_bce": round(1.0 - PROTOCOLO["w_dice"], 4),
            "warmup_epochs": cfg["warmup_epochs"],
            "loss": {"dicebce": "Dice+BCE", "focaldice": "Dice+Focal",
                     "lovasz": "Lovasz+BCE"}[PROTOCOLO["loss"]],
            "dice_modo": PROTOCOLO["dice_modo"],
            "seleccion": PROTOCOLO["seleccion"],
            "muestreo": PROTOCOLO["muestreo"],
            "excluir_train": (Path(base.excluir_train).name if base.excluir_train else None),
            "n_train": n_train, "n_train_excluidas": n_excluidas,
            "incluir_train": (Path(base.incluir_train).name
                              if getattr(base, "incluir_train", None) else None),
            "pasos_min_epoca": getattr(base, "pasos_min_epoca", 0),
            "optimizer": "AdamW",
            "scheduler": ("LinearWarmup+CosineAnnealingLR" if cfg["warmup_epochs"] > 0
                          else "CosineAnnealingLR"),
            "patience": PROTOCOLO["patience"], "semilla": semilla,
            "amp": usar_amp, "params_M": round(total_p / 1e6, 2),
            # propios de los modelos fundacionales
            "backbone": nombre_encoder(base), "congelar": cfg["congelar"],
            "params_entrenables_M": round(entren_p / 1e6, 2),
            "micro_batch": micro, "accum": accum,
            "bandas": BANDAS_PRITHVI, "norm": base.norm,
            "metadatos": config_metadatos(base),
        },
        "best_epoch": mejor_epoch,
        "val_iou_best": _num(mejor_val.get("iou")),
        "val_best": {k: _num(v) for k, v in mejor_val.items()},
        "test": {k: _num(v) for k, v in test_met.items()},
        "test_loss": _num(test_loss),
        **calib,
        "duracion_min": round(dur_min, 1),
        "seg_por_epoca": round(float(np.mean(seg_epocas)), 1) if seg_epocas else None,
        "vram_pico_gb": round(vram, 2) if vram else None,
        # una corrida reanudada puede haber pasado por varias GPUs: se listan todas,
        # porque seg_por_epoca y vram_pico_gb solo se comparan dentro de la misma GPU
        "gpu": " + ".join(gpus),
        "config_id": rid,
    }
    with open(out_dir / "resumen.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)

    # terminada: el checkpoint de reanudación (~3.6 GB con AdamW) ya no hace falta
    if ultimo.exists():
        ultimo.unlink()
    espejar(out_dir, base.mirror_dir, base.out_root)
    if base.mirror_dir:
        resto = Path(base.mirror_dir) / out_dir.relative_to(base.out_root) / "ultimo.pt"
        if resto.exists():
            resto.unlink()
    print(f"Resultados en {out_dir}/  (best.pt, history.csv, resumen.json)")

    del modelo, optim, scaler, train_loader, val_loader, test_loader
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return resumen


def reporte_humo(train_loader, accum, seg_epocas, vram, base, micro):
    """Extrapola la duración de una época completa y dice si cabe el micro-lote."""
    n_lotes = (len(train_loader) // accum) * accum
    seg = seg_epocas[0] if seg_epocas else float("nan")
    excluir = len(leer_excluir(base.excluir_train)) if base.excluir_train else 0
    n_train = len(list((Path(base.data_root) / "train" / "images").glob("*.tif"))) - excluir
    lotes_epoca = (n_train // micro // accum) * accum
    # el tiempo medido incluye 4 lotes de val; una época real evalúa val completo
    print("\n" + "=" * 60)
    print(f"HUMO: {n_lotes} micro-lotes de {micro} en {seg:.0f} s "
          f"(incluye 4 lotes de val)")
    if vram:
        print(f"VRAM pico: {vram:.1f} GB de "
              f"{torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
    est = seg / max(n_lotes, 1) * lotes_epoca / 60
    print(f"Época completa estimada (solo train): ~{est:.0f} min con {lotes_epoca} micro-lotes")
    print("=" * 60)
    return {"vram_pico_gb": vram, "min_por_epoca_train": est}


# ----------------------------------------------------------------------------
# Plan de corridas
# ----------------------------------------------------------------------------

def tabla_val(out_root, modelo="prithvi"):
    """Corridas terminadas de un modelo, SOLO métricas de validación."""
    filas = [f for f in recolectar_filas(out_root) if f["model"] == modelo]
    if not filas:
        return
    print(f"\n{modelo}: corridas terminadas (solo val)")
    print(f"{'run_id':<18}{'lr':>8}{'sem':>5}{'best_ep':>8}{'val_AUC-PR':>11}"
          f"{'val_IoU':>9}{'umbral':>8}{'val_IoU@u':>10}{'min':>7}")
    for f in sorted(filas, key=lambda f: -(f["val_auc_pr"] or -1)):
        print(f"{f['config_id']:<18}{f['lr']:>8}{f['semilla']:>5}{f['best_epoch']:>8}"
              f"{f['val_auc_pr']:>11.4f}{f['val_iou_best']:>9.4f}"
              f"{(f['umbral_val'] or float('nan')):>8.3f}"
              f"{(f['val_iou_umbral'] or float('nan')):>10.4f}{f['duracion_min']:>7.0f}")


def ganadora_barrido(out_root, modelo="prithvi", barrido="FT", configs=None):
    """config_id del barrido con mayor val AUC-PR (semilla 42), entre las corridas
    terminadas de `configs` (def: BARRIDOS[barrido]). Avisa si falta alguna o si la
    ventaja es < 0.01: entonces la decisión no es firme (ver la nota de semillas)."""
    configs = configs or BARRIDOS[barrido]
    filas = {f["config_id"]: f for f in recolectar_filas(out_root)
             if f["model"] == modelo and f["config_id"] in configs}
    if not filas:
        raise SystemExit(f"No hay corridas terminadas de {modelo} {configs} en {out_root}")
    faltan = [c for c in configs if c not in filas]
    if faltan:
        print(f"[aviso] {modelo}: el barrido no está completo, faltan: {faltan}")
    orden = sorted(filas, key=lambda c: -filas[c]["val_auc_pr"])
    g = orden[0]
    print(f"{modelo}: ganadora del barrido por val AUC-PR: {g} ({filas[g]['val_auc_pr']:.4f})")
    if len(orden) > 1:
        s = orden[1]
        dif = filas[g]["val_auc_pr"] - filas[s]["val_auc_pr"]
        print(f"  {s} queda a {dif:.4f}")
        if dif < 0.01:
            print("  [aviso] diferencia < 0.01: dentro del ruido entre semillas. Se elige "
                  "igual por val, pero conviene decirlo al reportar.")
    return g


def construir_parser():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelo", default="prithvi", choices=MODELOS_GFM,
                    help="encoder: prithvi (Prithvi-EO-2.0) | clay (Clay v1.5, solo congelado)")
    ap.add_argument("--data-root", default="/content/dataset_teselado")
    ap.add_argument("--out-root", default="/content/runs_gfm")
    ap.add_argument("--mirror-dir", default=None,
                    help="espejo en el Drive: corridas terminadas y checkpoints de reanudación")
    ap.add_argument("--configs", default=None,
                    help=f"config_id separados por comas: {', '.join(CONFIGS)} "
                         "(def: el barrido FT para prithvi, CONG para clay)")
    ap.add_argument("--semillas", default="42",
                    help="semillas separadas por comas (finales: 42,7,123)")
    ap.add_argument("--incluir-train", default=None,
                    help="solo estas teselas de train (subconjunto few-shot)")
    ap.add_argument("--pasos-min-epoca", type=int, default=0,
                    help="pasos del optimizador mínimos por época (few-shot; 0 = normal)")
    ap.add_argument("--excluir-train", default=None,
                    help="excluir_train_franja.csv: la misma franja que runs_limpio")
    ap.add_argument("--backbone", default="prithvi_eo_v2_300_tl", help="solo Prithvi")
    ap.add_argument("--pesos-clay", default="/content/pesos/clay_v15_encoder.pt",
                    help="encoder de Clay v1.5 extraído (si no existe, se descarga el "
                         "checkpoint de Hugging Face y se extrae ahí)")
    ap.add_argument("--norm", default="preentrenamiento",
                    choices=["preentrenamiento", "dataset"])
    ap.add_argument("--metadatos", default=None,
                    help="metadatos_teselas.csv: pasa fecha y ubicación a Prithvi TL "
                         "(prithvi_metadatos.ipynb); sin esto, como en las corridas principales")
    ap.add_argument("--coords", default="tiempo,ubicacion",
                    help="qué metadatos usar: tiempo, ubicacion o ambos")
    ap.add_argument("--orden-ubicacion", default="latlon", choices=["latlon", "lonlat"],
                    help="latlon = interfaz documentada del modelo (ver leer_metadatos)")
    ap.add_argument("--micro-batch", type=int, default=None,
                    help="micro-lote (def: 8 en fine-tuning completo, 16 congelado); "
                         "batch efectivo = 16 siempre")
    ap.add_argument("--checkpoint-cada", type=int, default=5,
                    help="épocas entre checkpoints de reanudación (0 = nunca)")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--amp", dest="amp", action="store_true", default=True)
    ap.add_argument("--no-amp", dest="amp", action="store_false")
    ap.add_argument("--humo", type=int, default=0,
                    help="prueba de humo: 1 época de N pasos del optimizador (N x 16 "
                         "teselas) con la primera config; mide VRAM y tiempo, no guarda nada")
    ap.add_argument("--dry-run", action="store_true")
    return ap


def main():
    base = construir_parser().parse_args()
    if base.configs is None:
        base.configs = ",".join(BARRIDOS["CONG" if base.modelo == "clay" else "FT"])
    configs = [c.strip() for c in base.configs.split(",") if c.strip()]
    validas = CONFIGS_POR_MODELO[base.modelo]
    malas = [c for c in configs if c not in validas]
    if malas:
        raise SystemExit(f"config_id no válido(s) para {base.modelo}: {malas}. "
                         f"Disponibles: {validas}")
    semillas = [int(s) for s in base.semillas.split(",") if s.strip()]

    print("Protocolo heredado de G3:", json.dumps(PROTOCOLO, ensure_ascii=False))
    if not base.excluir_train:
        print("[aviso] sin --excluir-train: no es comparable con runs_limpio")

    if base.humo:
        entrenar_corrida(configs[0], semillas[0], base, humo=base.humo)
        return

    plan = []
    for cid in configs:
        for s in semillas:
            out_dir = Path(base.out_root) / base.modelo / run_id(cid, s)
            hecha = (out_dir / "resumen.json").exists() or traer_del_espejo(out_dir, base)
            plan.append((cid, s, out_dir, hecha))
    print(f"\n{base.modelo}: {len(plan)} corridas ({sum(not p[3] for p in plan)} pendientes)")
    for cid, s, out_dir, hecha in plan:
        c = CONFIGS[cid]
        parcial = " (a medias: se reanuda)" if (out_dir / "ultimo.pt").exists() and not hecha else ""
        print(f"  {run_id(cid, s):<14} lr={c['lr']:<7} warmup={c['warmup_epochs']} "
              f"congelar={c['congelar']}  -> {'HECHA (se salta)' if hecha else 'pendiente'}{parcial}")
    if base.dry_run:
        print("\n--dry-run: no se ejecuta nada.")
        return

    fallidas = []
    for cid, s, out_dir, hecha in plan:
        if hecha:
            continue
        print("\n" + "#" * 78 + f"\n# {base.modelo} / {run_id(cid, s)}  ->  {out_dir}\n" + "#" * 78)
        try:
            entrenar_corrida(cid, s, base)
        except Exception:
            print(f"[ERROR] falló {base.modelo}/{run_id(cid, s)}:")
            traceback.print_exc()
            fallidas.append(run_id(cid, s))
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        csv_path, _ = escribir_csv(base.out_root, recolectar_filas(base.out_root))
        espejar(csv_path, base.mirror_dir, base.out_root)

    tabla_val(base.out_root, base.modelo)
    if fallidas:
        print(f"\nCorridas fallidas: {fallidas}")


if __name__ == "__main__":
    main()
