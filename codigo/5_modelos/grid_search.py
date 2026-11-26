"""
grid_search.py — Búsqueda de hiperparámetros sobre unet | deeplab | segformer.

Corre una lista de configuraciones definidas ABAJO (editables) reutilizando la
lógica de train.py dentro del mismo proceso (no por subprocess): así se importa
el dataset una sola vez por corrida y se evita el sobrecosto de arrancar Python
y CUDA en cada una.

Diseño de la búsqueda: se varía UN eje a la vez desde la config base (C1/S1),
no producto cartesiano. Con 50 épocas por corrida un grid completo sería
inviable en Colab, y para la tesis interesa el EFECTO de cada hiperparámetro,
no el óptimo global.

Métrica principal de ordenamiento: AUC-PR de VALIDACIÓN (independiente del
umbral y con línea base igual a la prevalencia, adecuada para el desbalance
fuerte de píxeles quemados). La configuración ganadora se elige con validación y
no con test: si se eligiera mirando el test, sus métricas quedarían sesgadas
hacia arriba. Las métricas de test van en el CSV solo para reportarlas. El IoU de
validación se reporta también porque es el criterio del mejor epoch dentro de
cada corrida.

Uso (Colab):
    !python grid_search.py --data-root /content/dataset_teselado --models unet
    !python grid_search.py --data-root /content/dataset_teselado --models deeplab
    !python grid_search.py --data-root /content/dataset_teselado --models segformer
    !python grid_search.py --data-root /content/dataset_teselado --dry-run   # solo lista

Es IDEMPOTENTE: si una corrida ya tiene resumen.json se salta, así que se puede
reanudar tras una desconexión de Colab volviendo a lanzar el mismo comando.

Salidas:
    runs_grid/<model>/<config_id>/{best.pt,history.csv,resumen.json}
    runs_grid/grid_resultados.csv     una fila por corrida, ordenado por AUC-PR de val
"""

import gc
import csv
import json
import time
import shutil
import argparse
import traceback
from pathlib import Path

import torch

from train import construir_parser, ejecutar_entrenamiento


# ----------------------------------------------------------------------------
# Configuraciones (editables)
# ----------------------------------------------------------------------------
# Base común a todas: epochs/patience/semilla/amp vienen de la CLI del grid.

# Grupo CNN: se aplica a unet y deeplab.
GRUPO_CNN = [
    # id, lr,     batch, w_dice, weight_decay, warmup
    {"config_id": "C1", "lr": 6e-4, "batch_size": 16, "w_dice": 0.5, "weight_decay": 1e-4, "warmup_epochs": 0},  # base
    {"config_id": "C2", "lr": 3e-4, "batch_size": 16, "w_dice": 0.5, "weight_decay": 1e-4, "warmup_epochs": 0},  # lr menor
    {"config_id": "C3", "lr": 1e-3, "batch_size": 16, "w_dice": 0.5, "weight_decay": 1e-4, "warmup_epochs": 0},  # lr mayor
    {"config_id": "C4", "lr": 6e-4, "batch_size":  8, "w_dice": 0.5, "weight_decay": 1e-4, "warmup_epochs": 0},  # batch menor
    {"config_id": "C5", "lr": 6e-4, "batch_size": 16, "w_dice": 0.7, "weight_decay": 1e-4, "warmup_epochs": 0},  # más Dice
]

# Grupo transformer: SegFormer desde cero necesita LR más suave y warmup.
GRUPO_SEGFORMER = [
    {"config_id": "S1", "lr": 6e-4, "batch_size": 16, "w_dice": 0.5, "weight_decay": 1e-4, "warmup_epochs": 0},  # base
    {"config_id": "S2", "lr": 3e-4, "batch_size": 16, "w_dice": 0.5, "weight_decay": 1e-4, "warmup_epochs": 0},
    {"config_id": "S3", "lr": 1e-4, "batch_size": 16, "w_dice": 0.5, "weight_decay": 1e-4, "warmup_epochs": 5},
    {"config_id": "S4", "lr": 6e-4, "batch_size":  8, "w_dice": 0.5, "weight_decay": 1e-4, "warmup_epochs": 5},
    {"config_id": "S5", "lr": 3e-4, "batch_size": 16, "w_dice": 0.7, "weight_decay": 1e-4, "warmup_epochs": 0},
]

GRUPOS_POR_MODELO = {
    "unet": GRUPO_CNN,
    "deeplab": GRUPO_CNN,
    "segformer": GRUPO_SEGFORMER,
}

# Ronda 2 (--ronda 2). La ronda 1 mostró que lr/batch/w_dice mueven el IoU en
# ±0.01: se dejan los de C1 (mejor AUC-PR de val) y se mueven pérdida, duración
# y muestreo. Toda la ronda elige el epoch por AUC-PR de val, para que el
# criterio dentro de la corrida sea el mismo con el que se comparan corridas.
# epochs/patience van por config y pisan los de la CLI: el best_epoch de la
# ronda 1 caía en 41-49 de 50, o sea que el cosine llegaba a 0 aún mejorando.
_BASE_R2 = {"lr": 6e-4, "batch_size": 16, "w_dice": 0.5, "weight_decay": 1e-4,
            "warmup_epochs": 0, "epochs": 100, "patience": 15,
            "seleccion": "auc_pr"}
_G3 = {**_BASE_R2, "loss": "focaldice", "dice_modo": "lote"}
GRUPO_R2 = [
    {**_BASE_R2, "config_id": "G1"},                                    # base de la ronda
    {**_BASE_R2, "config_id": "G2", "loss": "lovasz"},                  # Lovász + BCE
    {**_G3, "config_id": "G3"},                                         # focal + Dice por lote
    {**_BASE_R2, "config_id": "G4", "muestreo": "ponderado"},           # 1/3 por estrato de ha
    # G3 (la ganadora por val AUC-PR) repetida con otras semillas: mide cuánto
    # varía el resultado solo por la inicialización, el orden de las teselas y
    # las augmentaciones. La semilla de la config pisa la de la CLI.
    {**_G3, "config_id": "G3_s7", "semilla": 7},
    {**_G3, "config_id": "G3_s123", "semilla": 123},
]
GRUPO_CNN_R2 = GRUPO_R2          # nombre anterior, lo usa prueba_sintetica.py

# Corridas finales: G3 con las tres semillas, idénticas para los tres modelos
# (principio de equidad: mismo train.py y misma configuración, solo cambia
# --model). Se piden con --configs FINALES.
FINALES = ["G3", "G3_s7", "G3_s123"]

GRUPOS_POR_RONDA = {
    1: GRUPOS_POR_MODELO,
    2: {"unet": GRUPO_R2, "deeplab": GRUPO_R2, "segformer": GRUPO_R2},
}

MODELOS = list(GRUPOS_POR_MODELO)

# Flags de train.py que una config puede fijar (si no, queda el default de
# train.py, que reproduce la ronda 1).
OPCIONALES = {"loss": "--loss", "dice_modo": "--dice-modo",
              "seleccion": "--seleccion", "muestreo": "--muestreo"}

# Columnas del CSV resumen, en orden.
COLUMNAS = [
    "model", "config_id",
    "lr", "batch_size", "w_dice", "weight_decay", "warmup_epochs",
    "epochs", "patience", "semilla", "params_M",
    "best_epoch", "val_iou_best",
    "val_auc_pr", "val_auc_roc", "val_f1", "val_precision", "val_recall",
    "test_iou", "test_f1", "test_precision", "test_recall",
    "test_auc_pr", "test_auc_roc",
    "duracion_min",
    # añadidas en la ronda 2 (al final para no mover las columnas de la ronda 1)
    "loss", "dice_modo", "seleccion", "muestreo",
    "umbral_val", "val_iou_umbral", "val_f1_umbral",
    "test_iou_umbral", "test_f1_umbral",
    # franja de separación (vacías en las corridas sin exclusión)
    "n_train", "excluir_train",
]


# ----------------------------------------------------------------------------
# Utilidades
# ----------------------------------------------------------------------------

def construir_args(modelo, cfg, base):
    """Arma el Namespace de train.py a partir de una config del grid.

    Se pasa por el parser de train.py (en vez de fabricar el Namespace a mano)
    para heredar sus defaults y su validación: si mañana train.py gana un flag,
    el grid lo hereda sin tocar nada.
    """
    argv = [
        "--model", modelo,
        "--data-root", base.data_root,
        "--out-dir", str(Path(base.out_root) / modelo / cfg["config_id"]),
        "--epochs", str(cfg.get("epochs", base.epochs)),
        "--patience", str(cfg.get("patience", base.patience)),
        "--semilla", str(cfg.get("semilla", base.semilla)),
        "--num-workers", str(base.num_workers),
        "--lr", str(cfg["lr"]),
        "--batch-size", str(cfg["batch_size"]),
        "--w-dice", str(cfg["w_dice"]),
        "--weight-decay", str(cfg["weight_decay"]),
        "--warmup-epochs", str(cfg["warmup_epochs"]),
    ]
    for clave, flag in OPCIONALES.items():
        if clave in cfg:
            argv += [flag, str(cfg[clave])]
    if base.inventario:
        argv += ["--inventario", base.inventario]
    if getattr(base, "excluir_train", None):
        argv += ["--excluir-train", base.excluir_train]
    if base.amp:
        argv.append("--amp")
    args = construir_parser().parse_args(argv)
    args.config_id = cfg["config_id"]
    return args


def fila_desde_resumen(resumen):
    """Aplana un resumen.json a la fila del CSV."""
    cfg = resumen.get("config", {})
    test = resumen.get("test", {})
    # val_best = métricas de validación en la época guardada como best.pt
    val = resumen.get("val_best", {})
    return {
        "model": resumen.get("model"),
        "config_id": resumen.get("config_id"),
        "lr": cfg.get("lr"),
        "batch_size": cfg.get("batch_size"),
        "w_dice": cfg.get("w_dice"),
        "weight_decay": cfg.get("weight_decay"),
        "warmup_epochs": cfg.get("warmup_epochs"),
        "epochs": cfg.get("epochs"),
        "patience": cfg.get("patience"),
        "semilla": cfg.get("semilla"),
        "params_M": cfg.get("params_M"),
        "best_epoch": resumen.get("best_epoch"),
        "val_iou_best": resumen.get("val_iou_best"),
        "val_auc_pr": val.get("auc_pr"),
        "val_auc_roc": val.get("auc_roc"),
        "val_f1": val.get("f1"),
        "val_precision": val.get("precision"),
        "val_recall": val.get("recall"),
        "test_iou": test.get("iou"),
        "test_f1": test.get("f1"),
        "test_precision": test.get("precision"),
        "test_recall": test.get("recall"),
        "test_auc_pr": test.get("auc_pr"),
        "test_auc_roc": test.get("auc_roc"),
        "duracion_min": resumen.get("duracion_min"),
        # corridas de la ronda 1 no traen estos campos: quedan vacíos (salvo
        # que se les haya pasado calibrar_umbral.py)
        "loss": cfg.get("loss"),
        "dice_modo": cfg.get("dice_modo"),
        "seleccion": cfg.get("seleccion"),
        "muestreo": cfg.get("muestreo"),
        "n_train": cfg.get("n_train"),
        "excluir_train": cfg.get("excluir_train"),
        "umbral_val": resumen.get("umbral_val"),
        "val_iou_umbral": resumen.get("val_umbral_val", {}).get("iou"),
        "val_f1_umbral": resumen.get("val_umbral_val", {}).get("f1"),
        "test_iou_umbral": resumen.get("test_umbral_val", {}).get("iou"),
        "test_f1_umbral": resumen.get("test_umbral_val", {}).get("f1"),
    }


def recolectar_filas(out_root):
    """Lee todos los resumen.json bajo out_root/<model>/<config_id>/."""
    filas = []
    for rj in sorted(Path(out_root).glob("*/*/resumen.json")):
        try:
            with open(rj, encoding="utf-8") as f:
                resumen = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            print(f"  [aviso] no se pudo leer {rj}: {e}")
            continue
        # el config_id puede faltar si la corrida se hizo con train.py suelto:
        # se recupera del nombre de la carpeta
        resumen.setdefault("config_id", rj.parent.name)
        resumen.setdefault("model", rj.parent.parent.name)
        filas.append(fila_desde_resumen(resumen))
    return filas


def sincronizar_desde_espejo(out_root, espejo):
    """Trae del espejo (Drive) las corridas ya terminadas que falten en local.

    Permite reanudar en una sesión NUEVA de Colab: el disco de /content se
    borra al desconectar, pero el espejo en Drive sobrevive, así que el plan
    vuelve a ver como HECHAS las corridas de sesiones anteriores.
    """
    if not espejo or not Path(espejo).exists():
        return 0
    n = 0
    for rj in sorted(Path(espejo).glob("*/*/resumen.json")):
        destino = Path(out_root) / rj.parent.parent.name / rj.parent.name
        if (destino / "resumen.json").exists():
            continue
        shutil.copytree(rj.parent, destino, dirs_exist_ok=True)
        n += 1
    if n:
        print(f"Recuperadas {n} corridas del espejo {espejo}")
    return n


def espejar(ruta, espejo, out_root):
    """Copia una corrida (o el CSV) al espejo, conservando la ruta relativa.

    Se llama al TERMINAR cada corrida, no en cada época: son ~100 MB por
    best.pt y escribir en Drive es lento. Así una desconexión pierde como
    mucho la corrida en curso, no el grid entero.
    """
    if not espejo:
        return
    ruta = Path(ruta)
    destino = Path(espejo) / ruta.relative_to(out_root)
    try:
        if ruta.is_dir():
            shutil.copytree(ruta, destino, dirs_exist_ok=True)
        else:
            destino.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ruta, destino)
    except OSError as e:
        # que falle el respaldo (Drive lleno, sin montar) no debe tumbar el grid
        print(f"  [aviso] no se pudo espejar {ruta} -> {destino}: {e}")


def extras(cfg):
    """Texto con lo que una config de la ronda 2 cambia respecto a la ronda 1."""
    partes = [f"{k}={cfg[k]}" for k in ("epochs", "patience", "semilla", *OPCIONALES)
              if k in cfg]
    return ("  " + " ".join(partes)) if partes else ""


def _clave(valor):
    """Ordena descendente dejando los None (corridas sin métrica) al final."""
    return valor if isinstance(valor, (int, float)) else float("-inf")


def escribir_csv(out_root, filas):
    """Escribe grid_resultados.csv ordenado por AUC-PR de validación descendente."""
    filas = sorted(filas, key=lambda f: _clave(f["val_auc_pr"]), reverse=True)
    destino = Path(out_root) / "grid_resultados.csv"
    destino.parent.mkdir(parents=True, exist_ok=True)
    with open(destino, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNAS)
        w.writeheader()
        w.writerows(filas)
    return destino, filas


def reportar(filas):
    if not filas:
        print("No hay corridas completadas todavía.")
        return
    # la selección usa SOLO validación; el test se imprime para reportarlo
    por_auc = max(filas, key=lambda f: _clave(f["val_auc_pr"]))
    por_iou = max(filas, key=lambda f: _clave(f["val_iou_best"]))
    print("\n" + "=" * 83)
    print(f"{'':<34}{'-- validación --':^16}{'------ test ------':^26}")
    print(f"{'model':<10}{'cfg':<6}{'lr':>8}{'bs':>5}{'warm':>5}"
          f"{'AUC-PR':>8}{'IoU':>8}{'AUC-PR':>9}{'AUC-ROC':>9}{'IoU':>8}{'min':>7}")
    print("-" * 83)
    for f in sorted(filas, key=lambda f: _clave(f["val_auc_pr"]), reverse=True):
        print(f"{str(f['model']):<10}{str(f['config_id']):<6}"
              f"{_clave(f['lr']):>8.0e}{str(f['batch_size']):>5}"
              f"{str(f['warmup_epochs']):>5}"
              f"{_clave(f['val_auc_pr']):>8.4f}{_clave(f['val_iou_best']):>8.4f}"
              f"{_clave(f['test_auc_pr']):>9.4f}{_clave(f['test_auc_roc']):>9.4f}"
              f"{_clave(f['test_iou']):>8.4f}{_clave(f['duracion_min']):>7.1f}")
    print("-" * 83)
    print(f"MEJOR por val AUC-PR (principal): {por_auc['model']} / "
          f"{por_auc['config_id']}  val AUC-PR={por_auc['val_auc_pr']}  "
          f"-> test AUC-PR={por_auc['test_auc_pr']}  test IoU={por_auc['test_iou']}")
    print(f"MEJOR por val IoU:                {por_iou['model']} / "
          f"{por_iou['config_id']}  val IoU={por_iou['val_iou_best']}  "
          f"-> test IoU={por_iou['test_iou']}  test AUC-PR={por_iou['test_auc_pr']}")
    print("=" * 83)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Grid search de hiperparámetros para los tres modelos.")
    ap.add_argument("--data-root", default="/content/dataset_teselado")
    ap.add_argument("--out-root", default="runs_grid")
    ap.add_argument("--mirror-dir", default=None,
                    help="carpeta de respaldo (ej. en Drive): cada corrida "
                         "terminada se copia ahí y de ahí se reanuda")
    ap.add_argument("--models", default=",".join(MODELOS),
                    help=f"lista separada por comas: {','.join(MODELOS)}")
    ap.add_argument("--only", default=None,
                    help="atajo para correr un solo modelo (equivale a --models X)")
    ap.add_argument("--configs", default=None,
                    help="subconjunto de config_id a correr, ej. C1,C3 (def: todas)")
    # Valores más cortos que en la corrida final: el grid busca tendencias, no
    # el modelo definitivo. El ganador se re-entrena luego con train.py.
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--amp", dest="amp", action="store_true", default=True,
                    help="mixed precision (activado por defecto)")
    ap.add_argument("--no-amp", dest="amp", action="store_false")
    ap.add_argument("--ronda", type=int, default=1, choices=sorted(GRUPOS_POR_RONDA),
                    help="1: C1-C5/S1-S5 (hiperparámetros); 2: G1-G4 (pérdida, "
                         "duración y muestreo) + G3_s7/G3_s123 (semillas); "
                         "los tres modelos")
    ap.add_argument("--inventario", default=None,
                    help="inventario_teselas.csv para las configs con muestreo "
                         "ponderado (def: <data-root>/inventario_teselas.csv)")
    ap.add_argument("--excluir-train", default=None,
                    help="teselas de train a no cargar en TODAS las corridas (franja de "
                         "separación, excluir_train_franja.csv); usar con un --out-root propio")
    ap.add_argument("--dry-run", action="store_true",
                    help="lista las corridas pendientes y sale")
    base = ap.parse_args()

    modelos = [base.only] if base.only else [m.strip() for m in base.models.split(",")]
    modelos = [m for m in modelos if m]
    grupos = GRUPOS_POR_RONDA[base.ronda]
    desconocidos = [m for m in modelos if m not in grupos]
    if desconocidos:
        raise SystemExit(f"Modelo(s) sin configs en la ronda {base.ronda}: "
                         f"{desconocidos}. Opciones: {list(grupos)}")

    filtro = ({c.strip().upper() for c in base.configs.split(",")}
              if base.configs else None)
    if filtro:
        # un typo en --configs dejaría el plan vacío sin decir por qué
        # en mayúsculas, igual que el filtro: G3_s7 se puede pedir como g3_s7
        validos = {c["config_id"].upper() for m in modelos
                   for c in grupos[m]}
        sobran = filtro - validos
        if sobran:
            raise SystemExit(f"config_id no reconocido(s) para {modelos}: "
                             f"{sorted(sobran)}. Disponibles: {sorted(validos)}")

    # antes de planificar: recuperar lo que ya se corrió en sesiones previas
    sincronizar_desde_espejo(base.out_root, base.mirror_dir)

    # plan de corridas
    plan = []
    for modelo in modelos:
        for cfg in grupos[modelo]:
            if filtro and cfg["config_id"].upper() not in filtro:
                continue
            out_dir = Path(base.out_root) / modelo / cfg["config_id"]
            plan.append((modelo, cfg, out_dir, (out_dir / "resumen.json").exists()))

    pendientes = [p for p in plan if not p[3]]
    print(f"Grid: {len(plan)} corridas planificadas "
          f"({len(pendientes)} pendientes, {len(plan) - len(pendientes)} ya hechas)")
    for modelo, cfg, out_dir, hecha in plan:
        estado = "HECHA (se salta)" if hecha else "pendiente"
        print(f"  {modelo:<10} {cfg['config_id']:<4} lr={cfg['lr']:<7} "
              f"bs={cfg['batch_size']:<3} w_dice={cfg['w_dice']} "
              f"wd={cfg['weight_decay']} warmup={cfg['warmup_epochs']}"
              f"{extras(cfg)}  -> {estado}")

    if base.dry_run:
        print("\n--dry-run: no se ejecuta nada.")
        return

    t0 = time.time()
    fallidas = []
    for i, (modelo, cfg, out_dir, hecha) in enumerate(plan, 1):
        if hecha:
            continue
        print("\n" + "#" * 78)
        print(f"# [{i}/{len(plan)}] {modelo} / {cfg['config_id']}  ->  {out_dir}")
        print("#" * 78)
        try:
            args = construir_args(modelo, cfg, base)
            ejecutar_entrenamiento(args)
            espejar(out_dir, base.mirror_dir, base.out_root)
        except Exception:
            # una config que revienta (p.ej. OOM con batch grande) no debe
            # tumbar el resto del grid: se anota y se sigue
            print(f"[ERROR] falló {modelo}/{cfg['config_id']}:")
            traceback.print_exc()
            fallidas.append(f"{modelo}/{cfg['config_id']}")
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        # se reescribe el CSV tras cada corrida: si Colab se desconecta, lo
        # acumulado hasta ahí ya quedó guardado
        csv_path, _ = escribir_csv(base.out_root, recolectar_filas(base.out_root))
        espejar(csv_path, base.mirror_dir, base.out_root)

    destino, filas = escribir_csv(base.out_root, recolectar_filas(base.out_root))
    espejar(destino, base.mirror_dir, base.out_root)
    reportar(filas)
    if fallidas:
        print(f"\nCorridas fallidas: {fallidas}")
    print(f"\nCSV: {destino}")
    print(f"Tiempo total del grid: {(time.time() - t0)/60:.1f} min")


if __name__ == "__main__":
    main()
