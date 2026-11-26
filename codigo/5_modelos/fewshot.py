"""
fewshot.py — Corridas few-shot: un modelo, un nivel k (eventos de train) y varias
semillas, con el MISMO protocolo y la misma configuración que las corridas completas.

  unet          G3 de grid_search.py (train.ejecutar_entrenamiento)
  prithvi       Prithvi-EO-2.0 con fine-tuning completo, FT_5e-6 (prithvi/train_gfm.py)
  prithvi_cong  Prithvi-EO-2.0 con el encoder congelado, CONG_6e-4

Lo único que cambia frente a las corridas completas:
  --incluir-train   las teselas del subconjunto (fewshot_subconjuntos.py), que la
                    semilla elige: semilla 42 -> incluir_k{k}_s42.csv, etc. Los tres
                    modelos ven el mismo subconjunto con la misma semilla.
  --pasos-min-epoca con pocos eventos una época son 3-4 pasos; se repite el train
                    sin reemplazo hasta completar N pasos (def. 50).
La configuración NO se re-ajusta por k (limitación declarada): es la ganadora con
todos los datos.

Salida: <out-root>/k{k}/<carpeta>/<config_id>/{best.pt, history.csv, resumen.json},
con los nombres de las corridas completas (unet/G3_s7, prithvi/FT_5e-6_s7,
prithvi/CONG_6e-4_s7). Es idempotente: con --mirror-dir cada corrida se copia al
Drive al terminar y las hechas se saltan; Prithvi además reanuda a mitad de
corrida desde su checkpoint (cada 5 épocas).

Predicciones top (--exportar-top, def. 10): cuando las semillas de ese modelo y k
están terminadas, se elige la de mayor val AUC-PR (como en la tabla final) y se
exportan con predecir.py sus 10 mejores y 10 peores teselas de test (GeoTIFF
georreferenciados + ranking_test.csv con las 1349). Con --referencia (carpeta de
predicciones exportadas de otro modelo, p. ej. U-Net con todos los datos) predice
además ESAS mismas teselas, para comparar entre modelos y k sobre un conjunto fijo.
Salida: <mirror-dir o out-root>/_predicciones/k{k}/<modelo>_<config_id>/.

Espacio: el best.pt de Prithvi completo pesa ~0.6 GB. Se sube al Drive solo hasta
exportar las predicciones de ese k (para poder reanudar o exportar en otra sesión) y
luego se borra del Drive (queda en local); --guardar-pesos-ft lo conserva.

Uso (Colab, todos los .py en la misma carpeta):
    python fewshot.py --modelo unet --k 10 --subconjuntos /content/dataset_teselado/fewshot \\
        --data-root /content/dataset_teselado --excluir-train .../excluir_train_franja.csv \\
        --out-root /content/runs_fewshot --mirror-dir <Drive>/runs_fewshot
"""

import gc
import sys
import json
import argparse
from pathlib import Path

import torch

_AQUI = Path(__file__).resolve().parent
if (_AQUI / "prithvi").is_dir() and str(_AQUI / "prithvi") not in sys.path:
    sys.path.insert(0, str(_AQUI / "prithvi"))

from grid_search import _G3, construir_args, sincronizar_desde_espejo, espejar  # noqa: E402
from train import ejecutar_entrenamiento                                         # noqa: E402

MODELOS = {
    # alias: (carpeta de salida, config_id base, congelado)
    "unet": ("unet", "G3", None),
    "prithvi": ("prithvi", "FT_5e-6", False),
    "prithvi_cong": ("prithvi", "CONG_6e-4", True),
}
KS = [10, 25, 50, 100, 250]
# la mejor semilla para las predicciones se elige SIEMPRE entre las tres, aunque una
# invocación corra solo algunas: si falta alguna, se espera a que estén todas
SEMILLAS_FINALES = [42, 7, 123]


def config_id(base_cid, semilla):
    """G3 / G3_s7 / G3_s123, FT_5e-6 / FT_5e-6_s7 ...: igual que las corridas completas."""
    return base_cid if semilla == 42 else f"{base_cid}_s{semilla}"


def lista_incluir(args, k, semilla):
    ruta = Path(args.subconjuntos) / f"incluir_k{k}_s{semilla}.csv"
    if not ruta.exists():
        raise SystemExit(f"Falta {ruta}: corre antes fewshot_subconjuntos.py")
    return ruta


def correr_unet(args, k, semilla, out_root, espejo):
    cid = config_id("G3", semilla)
    out_dir = Path(out_root) / "unet" / cid
    if (out_dir / "resumen.json").exists():
        return "hecha"
    base = argparse.Namespace(data_root=args.data_root, out_root=str(out_root),
                              epochs=_G3["epochs"], patience=_G3["patience"],
                              semilla=semilla, num_workers=args.num_workers,
                              inventario=None, excluir_train=args.excluir_train, amp=args.amp)
    targs = construir_args("unet", {**_G3, "config_id": cid, "semilla": semilla}, base)
    targs.incluir_train = str(lista_incluir(args, k, semilla))
    targs.pasos_min_epoca = args.pasos_min_epoca
    targs.config_id = cid             # el k va en la carpeta (k{k}/), como en Prithvi
    ejecutar_entrenamiento(targs)
    espejar(out_dir, espejo, out_root)
    return "entrenada"


def correr_prithvi(args, alias, k, semilla, out_root, espejo):
    import train_gfm as tg
    _, cid, congelado = MODELOS[alias]
    argv = ["--modelo", "prithvi", "--data-root", args.data_root,
            "--out-root", str(out_root), "--backbone", args.backbone,
            "--incluir-train", str(lista_incluir(args, k, semilla)),
            "--pasos-min-epoca", str(args.pasos_min_epoca),
            "--num-workers", str(args.num_workers),
            "--micro-batch", str(16 if congelado else args.micro_batch)]
    if espejo:
        argv += ["--mirror-dir", str(espejo)]
    if args.excluir_train:
        argv += ["--excluir-train", args.excluir_train]
    if not args.amp:
        argv.append("--no-amp")
    base = tg.construir_parser().parse_args(argv)
    out_dir = Path(out_root) / "prithvi" / tg.run_id(cid, semilla)
    if (out_dir / "resumen.json").exists() or tg.traer_del_espejo(out_dir, base):
        return "hecha"
    tg.entrenar_corrida(cid, semilla, base)
    return "entrenada"


def resumen_de(rel, out_root, espejo):
    """resumen.json de una corrida, local o en el espejo (None si no está terminada)."""
    for raiz in (out_root, espejo):
        if raiz and (Path(raiz) / rel / "resumen.json").exists():
            with open(Path(raiz) / rel / "resumen.json", encoding="utf-8") as f:
                return json.load(f)
    return None


def exportar_top(args, k, semillas, out_root, espejo):
    """Predicciones top de la semilla con mejor val AUC-PR. Devuelve True si quedaron
    exportadas (ahora o antes) y False si todavía no se puede (faltan semillas o pesos)."""
    carpeta, cid, _ = MODELOS[args.modelo]
    corridas = []
    for s in semillas:
        rel = Path(carpeta) / config_id(cid, s)
        r = resumen_de(rel, out_root, espejo)
        if r is None:
            print(f"[predicciones] faltan semillas de {args.modelo} k={k}: se exportan al terminar")
            return False
        corridas.append((r["val_best"]["auc_pr"], s, rel))
    # mayor val AUC-PR; en un empate exacto gana la primera en el orden 42, 7, 123
    val, semilla, rel = max(corridas, key=lambda c: c[0])
    raiz_pred = Path(args.mirror_dir or args.out_root) / "_predicciones" / f"k{k}"
    destino = raiz_pred / f"{args.modelo}_{config_id(cid, semilla)}"
    tareas = [(destino, [])]
    if args.referencia:
        tareas.append((destino / "referencia", ["--teselas-de", args.referencia]))
    pendientes = [(d, extra) for d, extra in tareas
                  if not (d / "resumen_predicciones.json").exists()]
    if not pendientes:
        print(f"[predicciones] ya exportadas: {destino}")
        return True
    run_dir = next((Path(r) / rel for r in (out_root, espejo)
                    if r and (Path(r) / rel / "best.pt").exists()), None)
    if run_dir is None:
        print(f"[predicciones] AVISO: no está el best.pt de {rel} (ni local ni en el espejo); "
              f"no se pueden exportar sus predicciones")
        return False

    por_semilla = ", ".join(f"{s}={v:.4f}" for v, s, _ in sorted(corridas, key=lambda c: c[1]))
    print()
    print(f"[predicciones] {args.modelo} k={k}: semilla {semilla} (val AUC-PR {val:.4f}; "
          f"semillas: {por_semilla})")
    import predecir
    argv_prev = sys.argv
    try:
        for d, extra in pendientes:
            sys.argv = ["predecir.py", "--run-dir", str(run_dir), "--data-root", args.data_root,
                        "--split", "test", "--top", str(args.exportar_top), "--out-dir", str(d),
                        "--num-workers", str(args.num_workers), *extra]
            if args.amp:
                sys.argv.append("--amp")
            predecir.main()
    finally:
        sys.argv = argv_prev
    destino.mkdir(parents=True, exist_ok=True)
    with open(destino / "seleccion.json", "w", encoding="utf-8") as f:
        json.dump({"modelo": args.modelo, "k": k, "semilla_elegida": semilla,
                   "criterio": "val AUC-PR", "run_dir": str(run_dir),
                   "val_auc_pr_por_semilla": {s: v for v, s, _ in corridas},
                   "referencia": args.referencia}, f, indent=2, ensure_ascii=False)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return True


def limpiar_pesos_ft(args, semillas, out_root, espejo):
    """Borra del Drive los best.pt de Prithvi completo de este k (quedan en local)."""
    carpeta, cid, congelado = MODELOS[args.modelo]
    if not espejo or congelado is not False or args.guardar_pesos_ft:
        return
    for s in semillas:
        pesado = Path(espejo) / carpeta / config_id(cid, s) / "best.pt"
        if pesado.exists():
            pesado.unlink()
            print(f"  best.pt borrado del Drive: {pesado}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelo", required=True, choices=list(MODELOS))
    ap.add_argument("--k", type=int, required=True, help=f"eventos de train ({KS})")
    ap.add_argument("--semillas", default="42,7,123")
    ap.add_argument("--subconjuntos", required=True,
                    help="carpeta con incluir_k{k}_s{semilla}.csv")
    ap.add_argument("--data-root", default="/content/dataset_teselado")
    ap.add_argument("--excluir-train", default=None, help="excluir_train_franja.csv")
    ap.add_argument("--out-root", default="/content/runs_fewshot")
    ap.add_argument("--mirror-dir", default=None)
    ap.add_argument("--pasos-min-epoca", type=int, default=50)
    ap.add_argument("--micro-batch", type=int, default=8,
                    help="micro-lote de Prithvi completo (el de runs_gfm/micro_batch.json)")
    ap.add_argument("--backbone", default="prithvi_eo_v2_300_tl")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--amp", dest="amp", action="store_true", default=True)
    ap.add_argument("--no-amp", dest="amp", action="store_false")
    ap.add_argument("--guardar-pesos-ft", action="store_true",
                    help="conserva en el Drive el best.pt de Prithvi completo")
    ap.add_argument("--exportar-top", type=int, default=10,
                    help="mejores y peores teselas de test a exportar de la mejor semilla "
                         "(por val AUC-PR) al terminar las semillas; 0 = no exportar")
    ap.add_argument("--referencia", default=None,
                    help="carpeta de predicciones de otro modelo: también se predicen esas "
                         "teselas (p. ej. U-Net con todos los datos)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    semillas = [int(s) for s in args.semillas.split(",") if s.strip()]
    out_root = Path(args.out_root) / f"k{args.k}"
    espejo = Path(args.mirror_dir) / f"k{args.k}" if args.mirror_dir else None
    carpeta, cid, _ = MODELOS[args.modelo]
    if args.modelo == "unet":
        sincronizar_desde_espejo(out_root, espejo)

    print(f"Few-shot: {args.modelo} ({cid}) | k={args.k} eventos | semillas {semillas} | "
          f"época mínima {args.pasos_min_epoca} pasos | salida {out_root}")
    for s in semillas:
        hecha = (out_root / carpeta / config_id(cid, s) / "resumen.json").exists()
        print(f"  {carpeta}/{config_id(cid, s):<14} {lista_incluir(args, args.k, s).name:<24}"
              f" -> {'HECHA (local)' if hecha else 'pendiente o en el espejo'}")
    if args.dry_run:
        return

    for s in semillas:
        print("\n" + "#" * 78 + f"\n# {args.modelo} k={args.k} semilla {s}\n" + "#" * 78)
        if args.modelo == "unet":
            estado = correr_unet(args, args.k, s, out_root, espejo)
        else:
            estado = correr_prithvi(args, args.modelo, args.k, s, out_root, espejo)
        print(f"[{estado}] {args.modelo} k={args.k} semilla {s}")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # predicciones de la mejor semilla; los pesos pesados se borran del Drive solo
    # cuando ya no hacen falta (exportadas, o exportación desactivada)
    exportado = (exportar_top(args, args.k, SEMILLAS_FINALES, out_root, espejo)
                 if args.exportar_top else True)
    if exportado:
        limpiar_pesos_ft(args, SEMILLAS_FINALES, out_root, espejo)


if __name__ == "__main__":
    main()
