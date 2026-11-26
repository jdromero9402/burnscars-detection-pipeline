"""
balancear_dataset.py — Dataset con train equilibrado a nivel de tesela.

El teselado deja train con 76.8% de teselas con quemadura, fuera del rango 40-70%
que el propio teselar_dataset.py declara sano, y los tres modelos del benchmark
sobre-segmentan (recall > precision en los tres). Este script arma un train 50/50:

  POSITIVAS: de las teselas quemadas se conservan las N de MAYOR área quemada.
             El umbral no se busca iterando: se ordena por área y se corta en N,
             que es la misma respuesta de forma exacta. El umbral resultante se
             reporta (con las 3000 pedidas cae en ~1.77% del área ~ 80 ha).
  NEGATIVAS: se copian todas las reales y se completan con copias giradas
             (grupo diédrico D4 sin la identidad: 3 rotaciones, 2 reflexiones y
             las 2 transpuestas), aplicadas IGUAL a imagen y máscara.

VAL y TEST se copian intactos, byte a byte. Es deliberado: si se recortara o se
aumentara el conjunto de evaluación cambiaría su prevalencia, y el AUC-PR, la
precisión y el recall dejarían de ser comparables con las corridas anteriores.
Además nunca deben entrar teselas sintéticas donde se mide.

Las copias giradas son SOBREMUESTREO de la clase negativa, no información nueva:
dataset.py ya aplica flips y rot90 aleatorios a train en cada época. Conviene
nombrarlo así en el documento.

Requiere el inventario de inventario_teselas.py (área quemada por tesela). Corre
igual en local o en Colab; en Colab evita regenerar y volver a subir el zip de ~7 GB.
Determinista: con la misma semilla produce exactamente el mismo dataset.

Uso:
    python balancear_dataset.py --data-root <dataset_teselado> --salida <nuevo>
    python balancear_dataset.py ... --dry-run        # solo los conteos
"""

import csv
import shutil
import random
import argparse
import warnings
from pathlib import Path

import numpy as np
import rasterio
from rasterio.errors import NotGeoreferencedWarning

warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)

# Grupo diédrico D4 sin la identidad. Operan sobre los DOS últimos ejes, así que
# valen igual para la imagen (C,H,W) y para la máscara (H,W).
VARIANTES = {
    "g1": lambda a: np.rot90(a, 1, axes=(-2, -1)),
    "g2": lambda a: np.rot90(a, 2, axes=(-2, -1)),
    "g3": lambda a: np.rot90(a, 3, axes=(-2, -1)),
    "g4": lambda a: np.flip(a, axis=-1),                      # espejo horizontal
    "g5": lambda a: np.flip(a, axis=-2),                      # espejo vertical
    "g6": lambda a: np.swapaxes(a, -2, -1),                   # transpuesta
    "g7": lambda a: np.flip(np.swapaxes(a, -2, -1), axis=(-2, -1)),  # antitranspuesta
}
CLAVES_VARIANTES = list(VARIANTES)

MANIFIESTO = ["split", "nombre", "categoria", "origen", "variante",
              "frac_quemado", "ha_quemadas"]


def leer_inventario(ruta):
    with open(ruta, encoding="utf-8") as f:
        filas = list(csv.DictReader(f))
    for r in filas:
        r["frac_quemado"] = float(r["frac_quemado"])
        r["ha_quemadas"] = float(r["ha_quemadas"])
        r["es_quemada"] = int(r["es_quemada"])
    if not filas:
        raise SystemExit(f"Inventario vacío: {ruta}")
    return filas


def elegir_positivas(quemadas, n):
    """Las n de mayor área. Desempate por nombre para que sea reproducible aunque
    varias teselas tengan exactamente la misma fracción."""
    if len(quemadas) < n:
        raise SystemExit(
            f"Se piden {n} teselas quemadas pero solo hay {len(quemadas)}. "
            f"Baja --n-positivas o revisa el inventario.")
    orden = sorted(quemadas, key=lambda r: (-r["frac_quemado"], r["nombre"]))
    sel = orden[:n]
    return sel, sel[-1]["frac_quemado"], sel[-1]["ha_quemadas"]


def elegir_negativas(negativas, n_objetivo, rng):
    """Devuelve (negativas_reales_a_usar, copias_giradas).

    Si sobran negativas reales se submuestrea al cupo (no se aumenta nada); si
    faltan, se usan todas y se completan con giros. El submuestreo es un shuffle
    con semilla en vez de un corte alfabético, para no quedarse con los eventos
    de id más bajo.
    """
    orden = sorted(negativas, key=lambda r: r["nombre"])
    rng.shuffle(orden)
    if len(orden) >= n_objetivo:
        return orden[:n_objetivo], []
    return orden, planear_copias(orden, n_objetivo, rng)


def planear_copias(negativas, n_objetivo, rng):
    """Reparte las copias giradas por rondas: primero una variante distinta para
    cada tesela, y solo si aún falta cupo se pasa a una segunda ronda. Así el
    aumento se reparte parejo en vez de concentrarse en unas pocas teselas."""
    faltan = n_objetivo - len(negativas)
    if faltan <= 0:
        return []
    tope = len(negativas) * len(CLAVES_VARIANTES)
    if faltan > tope:
        raise SystemExit(
            f"Se piden {n_objetivo} negativas: hay {len(negativas)} reales y el "
            f"techo con las {len(CLAVES_VARIANTES)} variantes es {len(negativas) + tope}. "
            f"Sube --umbral-ha para admitir más teselas como negativas.")

    orden = list(negativas)          # ya viene barajado desde elegir_negativas
    # a cada tesela su propia permutación de variantes: dos teselas vecinas no
    # reciben el mismo giro en la misma ronda
    permutaciones = {r["nombre"]: rng.sample(CLAVES_VARIANTES, len(CLAVES_VARIANTES))
                     for r in orden}

    copias = []
    ronda = 0
    while len(copias) < faltan:
        for r in orden:
            if len(copias) >= faltan:
                break
            copias.append((r, permutaciones[r["nombre"]][ronda]))
        ronda += 1
    return copias


def _escribir(path, arr, perfil_base):
    """Escribe una tesela conservando dtype/crs/nodata. Sin transform, igual que
    teselar_dataset.py:494: la georreferenciación viaja en inventario_teselas.csv
    (y para una tesela girada el transform del original ya no la describe)."""
    perfil = {k: v for k, v in perfil_base.items()
              if k in {"driver", "dtype", "crs", "nodata"}}
    perfil.update(count=arr.shape[0], height=arr.shape[1], width=arr.shape[2])
    with rasterio.open(path, "w", **perfil) as dst:
        dst.write(arr)


def aplicar_variante(src_img, src_msk, dst_img, dst_msk, clave):
    """Aplica la MISMA transformación geométrica a imagen y máscara."""
    fn = VARIANTES[clave]
    with rasterio.open(src_img) as s:
        img, perfil_img = s.read(), s.profile
    with rasterio.open(src_msk) as s:
        msk, perfil_msk = s.read(), s.profile
    # .copy(): rot90/flip devuelven vistas con stride negativo y rasterio necesita
    # el arreglo contiguo
    _escribir(dst_img, np.ascontiguousarray(fn(img)), perfil_img)
    _escribir(dst_msk, np.ascontiguousarray(fn(msk)), perfil_msk)


def pct_px(filas):
    """% de píxeles quemados (el desbalance que gobierna la pérdida)."""
    return sum(r["frac_quemado"] for r in filas) / len(filas) * 100 if filas else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--data-root", required=True, help="dataset teselado de origen")
    ap.add_argument("--inventario", default=None,
                    help="inventario_teselas.csv (def: <data-root>/inventario_teselas.csv)")
    ap.add_argument("--salida", required=True, help="carpeta del dataset balanceado")
    ap.add_argument("--n-positivas", type=int, default=3000)
    ap.add_argument("--n-negativas", type=int, default=3000)
    ap.add_argument("--umbral-ha", type=float, default=10.0,
                    help="frontera negativa/quemada en hectáreas (def: 10, el del teselado)")
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true", help="solo reporta, no escribe")
    args = ap.parse_args()

    raiz = Path(args.data_root)
    salida = Path(args.salida)
    inv_path = Path(args.inventario) if args.inventario else raiz / "inventario_teselas.csv"
    if not inv_path.exists():
        raise SystemExit(f"Falta {inv_path}. Corre inventario_teselas.py primero.")

    inv = leer_inventario(inv_path)
    rng = random.Random(args.semilla)

    train = [r for r in inv if r["split"] == "train"]
    # La frontera se aplica sobre el área en hectáreas, no sobre la columna
    # es_quemada, para que --umbral-ha pueda moverla sin rehacer el inventario.
    quemadas = [r for r in train if r["ha_quemadas"] >= args.umbral_ha]
    negativas = [r for r in train if r["ha_quemadas"] < args.umbral_ha]

    sel_pos, frac_corte, ha_corte = elegir_positivas(quemadas, args.n_positivas)
    sel_neg, copias = elegir_negativas(negativas, args.n_negativas, rng)

    lineas = [
        "BALANCEO DEL DATASET",
        f"  origen : {raiz}",
        f"  salida : {salida}",
        f"  semilla: {args.semilla}   frontera negativa/quemada: {args.umbral_ha} ha",
        "",
        "TRAIN",
        f"  quemadas disponibles : {len(quemadas)}  -> se conservan {len(sel_pos)}"
        f"  (se descartan {len(quemadas) - len(sel_pos)})",
        f"  umbral resultante    : frac >= {frac_corte:.5f} = {frac_corte * 100:.2f}% "
        f"del área = {ha_corte:.0f} ha",
        f"  negativas disponibles: {len(negativas)}  -> se usan {len(sel_neg)} reales "
        f"+ {len(copias)} copias giradas = {len(sel_neg) + len(copias)}",
        f"  total train          : {len(sel_pos) + len(sel_neg) + len(copias)}"
        f"  ({len(sel_pos) / (len(sel_pos) + len(sel_neg) + len(copias)) * 100:.1f}% quemadas)",
        f"  teselas reales únicas: {len(train)} -> {len(sel_pos) + len(sel_neg)}"
        f"  ({(len(sel_pos) + len(sel_neg)) / len(train) * 100 - 100:+.1f}%)",
        "",
        "DESBALANCE A NIVEL DE PÍXEL (el que gobierna la pérdida y la línea base del AUC-PR)",
        f"  train antes  : {pct_px(train):.3f}%",
        f"  train después: {pct_px(sel_pos + sel_neg + [c[0] for c in copias]):.3f}%",
        "",
        "VAL y TEST: copia exacta, sin recorte ni aumento (prevalencia real intacta)",
    ]
    for sp in ("val", "test"):
        f = [r for r in inv if r["split"] == sp]
        if f:
            q = sum(1 for r in f if r["ha_quemadas"] >= args.umbral_ha)
            lineas.append(f"  {sp:5s}: {len(f)} teselas  ({q / len(f) * 100:.1f}% quemadas, "
                          f"{pct_px(f):.3f}% px quemados)")
    reporte = "\n".join(lineas)
    print(reporte)

    if args.dry_run:
        print("\n--dry-run: no se escribió nada.")
        return

    # ---- escritura ----
    print("\nEscribiendo...")
    for sp in ("train", "val", "test"):
        for sub in ("images", "masks"):
            (salida / sp / sub).mkdir(parents=True, exist_ok=True)

    manifiesto = []

    def registrar(split, nombre, categoria, origen, variante, r):
        manifiesto.append({"split": split, "nombre": nombre, "categoria": categoria,
                           "origen": origen, "variante": variante,
                           "frac_quemado": f"{r['frac_quemado']:.8f}",
                           "ha_quemadas": f"{r['ha_quemadas']:.2f}"})

    # train: positivas y negativas reales -> copia byte a byte
    for cat, grupo in (("positiva", sel_pos), ("negativa", sel_neg)):
        for r in grupo:
            for sub in ("images", "masks"):
                shutil.copy2(raiz / "train" / sub / r["nombre"],
                             salida / "train" / sub / r["nombre"])
            registrar("train", r["nombre"], cat, r["nombre"], "", r)
    print(f"  train reales: {len(sel_pos) + len(sel_neg)}")

    # train: negativas aumentadas
    for i, (r, clave) in enumerate(copias, 1):
        nuevo = f"{Path(r['nombre']).stem}_{clave}.tif"
        aplicar_variante(raiz / "train/images" / r["nombre"],
                         raiz / "train/masks" / r["nombre"],
                         salida / "train/images" / nuevo,
                         salida / "train/masks" / nuevo, clave)
        registrar("train", nuevo, "negativa_aug", r["nombre"], clave, r)
        if i % 500 == 0:
            print(f"  giradas: [{i}/{len(copias)}]")
    print(f"  train giradas: {len(copias)}")

    # val y test: copia exacta
    for sp in ("val", "test"):
        filas = [r for r in inv if r["split"] == sp]
        for r in filas:
            for sub in ("images", "masks"):
                shutil.copy2(raiz / sp / sub / r["nombre"],
                             salida / sp / sub / r["nombre"])
            cat = "positiva" if r["ha_quemadas"] >= args.umbral_ha else "negativa"
            registrar(sp, r["nombre"], cat, r["nombre"], "", r)
        print(f"  {sp}: {len(filas)} (copia exacta)")

    with open(salida / "manifiesto.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MANIFIESTO)
        w.writeheader()
        w.writerows(manifiesto)

    # el inventario viaja con el dataset: predecir.py lo necesita para
    # georreferenciar las predicciones
    shutil.copy2(inv_path, salida / "inventario_teselas.csv")

    with open(salida / "reporte_balanceo.txt", "w", encoding="utf-8") as f:
        f.write(reporte + "\n")

    print(f"\nListo: {len(manifiesto)} teselas en {salida}")
    print("  manifiesto.csv, reporte_balanceo.txt, inventario_teselas.csv")
    print(f"\nSiguiente paso: recalcular las estadísticas de normalización\n"
          f"  python stats.py --data-root {salida}")


if __name__ == "__main__":
    main()
