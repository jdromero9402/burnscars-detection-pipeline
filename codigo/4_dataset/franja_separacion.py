"""
franja_separacion.py — Franja de separación entre train y val/test, sin re-teselar.

El split por zonas no deja franja entre zonas de distinto conjunto, y la imagen de
un evento (~20 km) cruza el borde de su celda. Por eso hay teselas de test que
comparten terreno, imagen y a veces cicatriz con teselas de train (ver
clasificar_fuga.py). Este script arma la lista de teselas de TRAIN que hay que
descartar para que ninguna quede sobre una tesela de val/test, ni a menos de
BUFFER_PX píxeles de ella, en la misma temporada.

  - Se quita de train, no de val/test: val y test siguen siendo las mismas 1349
    teselas, comparables con todas las corridas anteriores.
  - "Misma temporada" = los intervalos dNBR [inicio - 40 d, fin + 40 d] de los dos
    eventos se cruzan (las ventanas PRE/POST de exportar_dataset_dnbr.py). El
    mismo terreno en otra fecha no se quita: es otro incendio y otra imagen (en
    pares de distinta fecha las máscaras no coinciden: 0% con IoU > 0.5).
  - BUFFER_PX = 112 (media tesela, ~3.4 km a 30 m): además de los píxeles
    compartidos, separa físicamente train de val/test, contra la autocorrelación
    espacial (Kattenborn et al., 2022).

No se re-exporta ni se re-tesela nada: dataset.py/train.py reciben la lista con
--excluir-train y no cargan esas teselas. La normalización (stats.json) sigue
siendo la de train completo: solo usa información de train, así que no filtra
nada de val/test.

Verificación incluida: con el train que queda, ninguna tesela de val/test debe
tener una tesela de train de la misma temporada a menos de BUFFER_PX (ni, por lo
tanto, superpuesta). Si alguna queda, el script falla.

Corre EN LOCAL (necesita los eventos padre de TANDA/images). Salidas, en
<TANDA>/dataset_teselado/:
    excluir_train_franja.csv     teselas de train a descartar (se sube al Drive)
    reporte_franja.txt           conteos antes/después y verificación

Uso:
    python codigo/4_dataset/franja_separacion.py
    python codigo/4_dataset/franja_separacion.py --buffer-px 224   # una tesela
"""

import csv
import sys
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clasificar_fuga as cf                                     # noqa: E402

SALIDA = cf.TANDA / "dataset_teselado" / "excluir_train_franja.csv"
REPORTE = cf.TANDA / "dataset_teselado" / "reporte_franja.txt"
BUFFER_PX = 112
COLUMNAS = ["nombre", "evento", "px_quemados", "n_eval_cerca", "eventos_eval_cerca"]


def intervalos(teselas, fechas, cfg):
    lo = np.empty(len(teselas), dtype=np.int64)
    hi = np.empty(len(teselas), dtype=np.int64)
    for i, (_, _, ev, _, _) in enumerate(teselas):
        _, fi, ff = fechas[ev]
        lo[i], hi[i] = cf.intervalo_dnbr(fi, ff, cfg["DIAS_PRE"], cfg["DIAS_POST"])
    return lo, hi


def vecinas_train(i, rect_buf, rect, idx_train, lo, hi, eps):
    """Teselas de train de la misma temporada que caen dentro de la tesela i
    agrandada BUFFER_PX por lado (o sea, a menos de BUFFER_PX de ella)."""
    j = idx_train[cf.cruces(rect_buf[i], rect[idx_train], eps)]
    return j[cf.separacion_dias(lo[i], hi[i], lo[j], hi[j]) == 0]


def calcular_exclusion(teselas, transforms, fechas, cfg, buffer_px):
    """Devuelve (excluir: bool por tesela, causantes: {j: set(eventos val/test)})."""
    tile = cfg["TILE"]
    rect = cf.rectangulos(teselas, transforms, tile)
    rect_buf = cf.rectangulos(teselas, transforms, tile, buffer_px)
    eps = abs(next(iter(transforms.values())).a) * 0.1
    lo, hi = intervalos(teselas, fechas, cfg)
    split = np.array([t[0] for t in teselas])
    idx_train = np.where(split == "train")[0]

    excluir = np.zeros(len(teselas), dtype=bool)
    causantes = {}
    for i in np.where(split != "train")[0]:
        for j in vecinas_train(i, rect_buf, rect, idx_train, lo, hi, eps):
            excluir[j] = True
            causantes.setdefault(int(j), set()).add(teselas[i][2])
    return excluir, causantes


def verificar(teselas, transforms, fechas, cfg, buffer_px, excluir):
    """Teselas de val/test que aún tienen train de la misma temporada a menos de
    buffer_px. Debe ser una lista vacía."""
    tile = cfg["TILE"]
    rect = cf.rectangulos(teselas, transforms, tile)
    rect_buf = cf.rectangulos(teselas, transforms, tile, buffer_px)
    eps = abs(next(iter(transforms.values())).a) * 0.1
    lo, hi = intervalos(teselas, fechas, cfg)
    split = np.array([t[0] for t in teselas])
    idx_train = np.where((split == "train") & ~excluir)[0]
    return [teselas[i][1] for i in np.where(split != "train")[0]
            if len(vecinas_train(i, rect_buf, rect, idx_train, lo, hi, eps))]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--buffer-px", type=int, default=BUFFER_PX,
                    help=f"separación mínima en píxeles (def: {BUFFER_PX} = media tesela, ~3.4 km)")
    ap.add_argument("--salida", default=str(SALIDA))
    args = ap.parse_args()
    cfg = cf.CONFIG

    teselas = cf.teselas_del_zip(cfg["ZIP"])
    transforms = cf.transforms_padres({t[2] for t in teselas}, cfg["CARPETAS_PADRES"])
    fechas = cf.fechas_eventos(cfg["SPLIT_EVENTOS"], cfg["CSV_EVENTOS"])
    px = pd.read_csv(cfg["CSV_TESELAS"]).set_index("nombre")["px_quemados"]
    pxq = np.array([int(px.get(Path(t[1]).stem, 0)) for t in teselas])
    split = np.array([t[0] for t in teselas])
    evento = np.array([t[2] for t in teselas])
    es_train = split == "train"

    excluir, causantes = calcular_exclusion(teselas, transforms, fechas, cfg, args.buffer_px)
    quedan_mal = verificar(teselas, transforms, fechas, cfg, args.buffer_px, excluir)

    # eventos de train que pierden todas sus teselas
    ev_train = pd.Series(evento[es_train])
    ex_train = pd.Series(excluir[es_train])
    por_evento = ex_train.groupby(ev_train.values).agg(["sum", "size"])
    ev_parcial = int(((por_evento["sum"] > 0) & (por_evento["sum"] < por_evento["size"])).sum())
    ev_total = int((por_evento["sum"] == por_evento["size"]).sum())

    n_tr, n_ex = int(es_train.sum()), int(excluir.sum())
    px_tr, px_ex = int(pxq[es_train].sum()), int(pxq[excluir].sum())
    km = args.buffer_px * 30 / 1000
    quemadas = pxq >= 0.00222 * 224 * 224            # mismo umbral (10 ha) del teselado
    lineas = [
        "FRANJA DE SEPARACIÓN train / val-test",
        f"  criterio: misma temporada (intervalos dNBR [inicio - {cfg['DIAS_PRE']} d, "
        f"fin + {cfg['DIAS_POST']} d] cruzados) y a menos de {args.buffer_px} px "
        f"(~{km:.1f} km) de una tesela de val o test",
        "",
        "TRAIN",
        f"  antes  : {n_tr} teselas, {px_tr:,} px quemados, "
        f"{quemadas[es_train].mean():.1%} teselas con quemadura",
        f"  se quitan: {n_ex} teselas ({n_ex / n_tr:.1%}), {px_ex:,} px quemados "
        f"({px_ex / px_tr:.1%} del quemado de train)",
        f"  después: {n_tr - n_ex} teselas, {px_tr - px_ex:,} px quemados, "
        f"{quemadas[es_train & ~excluir].mean():.1%} teselas con quemadura",
        f"  eventos de train afectados: {ev_parcial + ev_total} "
        f"({ev_parcial} pierden parte de sus teselas, {ev_total} las pierden todas)",
        "",
        "VAL y TEST: sin cambios (mismas teselas)",
        "",
        "VERIFICACIÓN: teselas de val/test que aún tienen train de la misma temporada "
        f"a menos de {args.buffer_px} px: {len(quedan_mal)}",
    ]
    reporte = "\n".join(lineas)
    print(reporte)
    if quedan_mal:
        sys.exit(f"La franja no quedó limpia (ej. {quedan_mal[:3]}): revisar")

    salida = Path(args.salida)
    with open(salida, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNAS)
        w.writeheader()
        for j in np.where(excluir)[0]:
            w.writerow({"nombre": teselas[j][1], "evento": teselas[j][2],
                        "px_quemados": int(pxq[j]),
                        "n_eval_cerca": len(causantes[int(j)]),
                        "eventos_eval_cerca": " ".join(sorted(causantes[int(j)]))})
    with open(salida.parent / REPORTE.name, "w", encoding="utf-8") as f:
        f.write(reporte + "\n")
    print(f"\nEscritos: {salida}\n          {salida.parent / REPORTE.name}")
    print("Sube excluir_train_franja.csv a la carpeta del Drive (sección 15 del notebook).")


if __name__ == "__main__":
    main()
