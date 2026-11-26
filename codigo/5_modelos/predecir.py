"""
predecir.py — Exporta las predicciones del conjunto de test como GeoTIFF.

Durante el entrenamiento las predicciones no se guardan: evaluar() en train.py
acumula TP/FP/FN y el histograma de probabilidades, y descarta los logits. Este
script recarga best.pt y escribe las N teselas mejor y peor segmentadas, para
poder mirar en QGIS DÓNDE falla el modelo y no solo cuánto.

Cada salida es un GeoTIFF de 4 bandas (todas float32: un GeoTIFF exige un único
dtype para todas sus bandas):
    1 prob     probabilidad de quemado (sigmoid del logit)
    2 binaria  prob >= umbral
    3 verdad   máscara real
    4 error    0=TN  1=TP  2=FP  3=FN

Georreferenciación: las teselas se escribieron sin transform (teselar_dataset.py
lo omite a propósito), así que el crs y el transform reales se leen de
inventario_teselas.csv, que los reconstruye desde el evento padre. Sin ese CSV
las salidas se escriben igual, pero sin georreferenciar.

El ranking se hace por SOFT DICE por tesela, no por IoU. El IoU se mide sobre la
binaria (prob >= umbral): en los incendios pequeños el modelo no pasa del umbral
en ningún píxel, la binaria queda vacía y el IoU es exactamente 0. Decenas de
teselas empatan ahí y el desempate por nombre elegía las "peores" al azar, todas
con la binaria en ceros. El soft Dice usa la probabilidad continua, la misma
fórmula que el término Dice de la pérdida (DiceBCELoss en train.py):

    soft_dice = (2·Σ(prob·verdad) + 1) / (Σprob + Σverdad + 1)

No empata en 0: separa "casi lo detectó" (prob 0.3-0.5 sobre el quemado) de "no
lo vio" (prob ≈ 0), y castiga la probabilidad alta fuera del quemado. El IoU y el
F1 se siguen calculando y van en el CSV y en el nombre del archivo.

Ambos se calculan aquí con reducción por muestra: SegMetrics acumula a nivel de
dataset y no se puede descomponer por tesela. Ojo al interpretarlos: el promedio
de los IoU por tesela NO es el IoU del conjunto que reporta resumen.json.

Sirve para los cinco modelos: los tradicionales (unet | deeplab | segformer) y los
modelos fundacionales (prithvi | clay). cargar_corrida.py reconstruye cada uno con su
dataset y su normalización a partir de best.pt (Clay necesita --pesos-clay).

Teselas fijas (--teselas-de): en vez de elegir sus propias mejores/peores, el
modelo predice las MISMAS teselas que exportó otro modelo, leídas de los nombres
de los .tif de esa carpeta, y conserva su rango (peor_01 de unet = peor_01 de
deeplab). Sirve para ver si las peores del modelo final son difíciles para todos
(problema de la tesela o de la etiqueta) o solo para él.

Uso:
    python predecir.py --run-dir runs/unet_final --data-root /content/dataset_teselado
    python predecir.py --run-dir ... --top 20 --umbral 0.4 --incluir-vacias
    python predecir.py --run-dir runs_grid/deeplab/C2 --data-root ... \\
        --teselas-de runs/unet_final/predicciones --rangos peor --out-dir ...
"""

import re
import csv
import json
import math
import argparse
import warnings
from pathlib import Path

import numpy as np
import rasterio
import torch
from rasterio.errors import NotGeoreferencedWarning
from rasterio.transform import Affine
from torch.utils.data import DataLoader, Subset

from cargar_corrida import cargar_corrida, contar_parametros, PESOS_CLAY_DEF

warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)

BANDAS = ["prob", "binaria", "verdad", "error"]
COLUMNAS = ["rango", "nombre", "soft_dice", "iou", "f1", "px_reales", "px_predichos",
            "frac_real", "frac_predicha"]

# nombre de una predicción exportada: rango, tesela, soft Dice (opcional), IoU.
# El mismo patrón usa extraer_originales_top.py.
PATRON_PREDICCION = re.compile(
    r"^((?:mejor|peor)_\d+)_(.+_\d+_\d+)(?:_sd[^_]*)?_iou[^_]*\.tif$")


def leer_teselas_de(carpeta, rangos):
    """[(rango, 'evento_XXXX_yi_xi.tif')] de las predicciones exportadas en
    `carpeta`, solo las cuyo rango empieza por alguno de `rangos`."""
    pares = []
    for p in sorted(Path(carpeta).glob("*.tif")):
        m = PATRON_PREDICCION.match(p.name)
        if m and m.group(1).split("_")[0] in rangos:
            pares.append((m.group(1), m.group(2) + ".tif"))
    return pares


def seleccion_fija(filas, pares):
    """Filas de `filas` cuyas teselas están en `pares`, con el rango de `pares`.
    Devuelve (seleccion, nombres que no están en el split)."""
    por_nombre = {r["nombre"]: r for r in filas}
    seleccion, faltan = [], []
    for rango, nombre in pares:
        if nombre in por_nombre:
            seleccion.append({**por_nombre[nombre], "rango": rango})
        else:
            faltan.append(nombre)
    return seleccion, faltan


def cargar_geo(ruta_inventario, split):
    """{nombre: (crs, Affine)} para el split pedido. Vacío si no hay inventario."""
    if not ruta_inventario or not Path(ruta_inventario).exists():
        return {}
    geo = {}
    with open(ruta_inventario, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] != split or not r["crs"]:
                continue
            geo[r["nombre"]] = (r["crs"],
                                Affine(*[float(r[f"t_{k}"]) for k in "abcdef"]))
    return geo


@torch.no_grad()
def metricas_por_tesela(modelo, loader, nombres, device, usar_amp, umbral):
    """Soft Dice, IoU y F1 de CADA tesela, con reducción por muestra (dim 1,2,3).

    Devuelve una lista de dicts en el orden del loader, que con shuffle=False
    coincide con `nombres` (que viene de BurnedAreaDataset.nombres, ordenado).
    """
    modelo.eval()
    filas = []
    i = 0
    for img, msk in loader:
        img = img.to(device, non_blocking=True)
        msk = msk.to(device, non_blocking=True)
        if usar_amp:
            with torch.cuda.amp.autocast():
                logits = modelo(img)
        else:
            logits = modelo(img)
        prob = torch.sigmoid(logits.float())
        pred = (prob >= umbral).float()
        t = (msk >= 0.5).float()

        inter = (pred * t).sum(dim=(1, 2, 3))
        suma = pred.sum(dim=(1, 2, 3)) + t.sum(dim=(1, 2, 3))
        union = suma - inter
        # union==0 -> tesela vacía y predicción vacía: el IoU no está definido.
        # Se marca nan en vez de inventar un 1.0 que contaminaría el ranking.
        iou = torch.where(union > 0, inter / union.clamp(min=1),
                          torch.full_like(union, float("nan")))
        f1 = torch.where(suma > 0, 2 * inter / suma.clamp(min=1),
                         torch.full_like(suma, float("nan")))
        # soft Dice sobre la probabilidad, con el mismo +1 que DiceBCELoss: nunca
        # es nan (una tesela vacía con prob ≈ 0 da ≈ 1) y no empata en 0
        soft = ((2 * (prob * t).sum(dim=(1, 2, 3)) + 1.0)
                / (prob.sum(dim=(1, 2, 3)) + t.sum(dim=(1, 2, 3)) + 1.0))

        n_px = t[0].numel()
        for j in range(img.size(0)):
            filas.append({
                "nombre": nombres[i + j],
                "soft_dice": float(soft[j]),
                "iou": float(iou[j]), "f1": float(f1[j]),
                "px_reales": int(t[j].sum()), "px_predichos": int(pred[j].sum()),
                "frac_real": float(t[j].mean()), "frac_predicha": float(pred[j].mean()),
                "_idx": i + j,
            })
        i += img.size(0)
    return filas


def escribir_prediccion(destino, prob, verdad, umbral, crs=None, transform=None):
    """GeoTIFF de 4 bandas a partir de la probabilidad y la máscara real.

    Las 4 bandas van en float32 aunque tres sean categóricas: un GeoTIFF tiene un
    único dtype para todas sus bandas, y mezclar obligaría a escribir dos archivos.
    """
    binaria = (prob >= umbral).astype(np.float32)
    v = (verdad >= 0.5).astype(np.float32)
    error = np.zeros_like(binaria)
    error[(binaria == 1) & (v == 1)] = 1      # TP
    error[(binaria == 1) & (v == 0)] = 2      # FP
    error[(binaria == 0) & (v == 1)] = 3      # FN

    perfil = dict(driver="GTiff", height=prob.shape[0], width=prob.shape[1],
                  count=4, dtype="float32", compress="lzw")
    if crs is not None and transform is not None:
        perfil.update(crs=crs, transform=transform)

    Path(destino).parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(destino, "w", **perfil) as dst:
        for i, arr in enumerate([prob.astype(np.float32), binaria, v, error], start=1):
            dst.write(arr, i)
            dst.set_band_description(i, BANDAS[i - 1])
    return destino


@torch.no_grad()
def escribir_seleccion(modelo, ds, seleccion, device, usar_amp, umbral,
                       geo, out_dir, batch_size):
    """Segunda pasada: re-infiere solo las teselas elegidas y las escribe.

    Se vuelve a inferir en vez de guardar las probabilidades de la primera
    pasada porque cuáles son las mejores no se sabe hasta terminarla, y retener
    1349 mapas de probabilidad en memoria no hace falta para escribir 20.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    indices = [s["_idx"] for s in seleccion]
    etiquetas = {s["_idx"]: (s["rango"], s["nombre"], s["soft_dice"], s["iou"])
                 for s in seleccion}
    loader = DataLoader(Subset(ds, indices), batch_size=batch_size, shuffle=False)

    sin_geo = []
    escritos = 0
    k = 0
    modelo.eval()
    for img, msk in loader:
        img_d = img.to(device, non_blocking=True)
        if usar_amp:
            with torch.cuda.amp.autocast():
                logits = modelo(img_d)
        else:
            logits = modelo(img_d)
        prob = torch.sigmoid(logits.float()).cpu().numpy()
        verdad = (msk.numpy() >= 0.5).astype(np.float32)

        for j in range(img.size(0)):
            idx = indices[k]
            rango, nombre, soft, iou = etiquetas[idx]
            k += 1
            crs, transform = geo.get(nombre, (None, None))
            if crs is None:
                sin_geo.append(nombre)
            iou_txt = "nan" if math.isnan(iou) else f"{iou:.3f}"
            escribir_prediccion(
                out_dir / f"{rango}_{Path(nombre).stem}_sd{soft:.3f}_iou{iou_txt}.tif",
                prob[j, 0], verdad[j, 0], umbral, crs, transform)
            escritos += 1
    return escritos, sin_geo


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--run-dir", required=True, help="carpeta con best.pt")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--inventario", default=None,
                    help="inventario_teselas.csv (def: <data-root>/inventario_teselas.csv)")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--out-dir", default=None, help="def: <run-dir>/predicciones")
    ap.add_argument("--top", type=int, default=10, help="cuántas mejores y cuántas peores")
    ap.add_argument("--umbral", type=float, default=None,
                    help="def: umbral_val del resumen.json de la corrida (calibrado "
                         "en validación); 0.5 si la corrida no lo tiene")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--incluir-vacias", action="store_true",
                    help="deja competir a las teselas sin quemadura real (por "
                         "defecto se excluyen: el ranking mide cómo se segmenta el "
                         "quemado; con ellas, las falsas alarmas pasan a las peores)")
    ap.add_argument("--teselas-de", default=None,
                    help="carpeta con predicciones exportadas de OTRO modelo: se "
                         "predicen esas mismas teselas, con su rango, en vez de "
                         "elegir mejores/peores propias")
    ap.add_argument("--rangos", default="mejor,peor",
                    help="con --teselas-de: qué rangos tomar (mejor, peor o ambos)")
    ap.add_argument("--pesos-clay", default=PESOS_CLAY_DEF,
                    help="encoder de Clay v1.5 extraído (solo corridas de Clay)")
    args = ap.parse_args()

    pares_fijos = None
    if args.teselas_de:
        rangos = {x.strip() for x in args.rangos.split(",") if x.strip()}
        pares_fijos = leer_teselas_de(args.teselas_de, rangos)
        if not pares_fijos:
            raise SystemExit(f"No hay predicciones {sorted(rangos)} en {args.teselas_de}")
        print(f"Teselas fijas: {len(pares_fijos)} de {args.teselas_de}")

    run_dir = Path(args.run_dir)
    if args.umbral is None:
        args.umbral = 0.5
        rj = run_dir / "resumen.json"
        if rj.exists():
            with open(rj, encoding="utf-8") as f:
                args.umbral = json.load(f).get("umbral_val", 0.5)
        print(f"Umbral de binarización: {args.umbral} "
              f"({'calibrado en val' if args.umbral != 0.5 else 'por defecto'})")
    out_dir = Path(args.out_dir) if args.out_dir else run_dir / "predicciones"
    inv = Path(args.inventario) if args.inventario else Path(args.data_root) / "inventario_teselas.csv"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    usar_amp = args.amp and device.type == "cuda"

    # el checkpoint guarda el nombre del modelo, así que no hay que repetirlo por CLI
    modelo, ds, ckpt, _ = cargar_corrida(run_dir, args.data_root, args.split, device,
                                         args.pesos_clay)
    nombre_modelo = ckpt["model_name"]
    total_p, _ = contar_parametros(modelo)
    print(f"Modelo: {nombre_modelo} ({total_p/1e6:.2f}M) epoch {ckpt.get('epoch')} "
          f"| dispositivo {device} | AMP {usar_amp}")

    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)
    geo = cargar_geo(inv, args.split)
    print(f"Split {args.split}: {len(ds)} teselas | georreferenciación para "
          f"{len(geo)} de ellas ({inv.name if inv.exists() else 'sin inventario'})")

    print("Pasada 1: métricas por tesela...")
    filas = metricas_por_tesela(modelo, loader, ds.nombres, device, usar_amp, args.umbral)

    # ranking completo a CSV (sirve más allá de las 20 que se exportan)
    out_dir.mkdir(parents=True, exist_ok=True)
    ranking = sorted(filas, key=lambda r: (-r["soft_dice"], r["nombre"]))
    with open(out_dir / f"ranking_{args.split}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNAS)
        w.writeheader()
        for pos, r in enumerate(ranking, 1):
            w.writerow({"rango": pos, "nombre": r["nombre"],
                        "soft_dice": f"{r['soft_dice']:.6f}",
                        "iou": f"{r['iou']:.6f}", "f1": f"{r['f1']:.6f}",
                        "px_reales": r["px_reales"], "px_predichos": r["px_predichos"],
                        "frac_real": f"{r['frac_real']:.8f}",
                        "frac_predicha": f"{r['frac_predicha']:.8f}"})

    # candidatas: por defecto solo teselas con quemadura real. Lo que interesa es
    # cómo segmenta el quemado; las vacías (soft Dice ≈ 1 si el modelo calla,
    # bajo si da falsas alarmas) entran con --incluir-vacias.
    cand = list(filas)
    if not args.incluir_vacias:
        cand = [r for r in cand if r["px_reales"] > 0]
    cand.sort(key=lambda r: (-r["soft_dice"], r["nombre"]))
    if not cand:
        raise SystemExit("Ninguna tesela candidata para el ranking.")

    if pares_fijos:
        seleccion, faltan = seleccion_fija(filas, pares_fijos)
        if faltan:
            print(f"AVISO: {len(faltan)} tesela(s) de --teselas-de no están en "
                  f"{args.split}: {', '.join(faltan)}")
        if not seleccion:
            raise SystemExit("Ninguna de las teselas fijas está en el split.")
    else:
        n = min(args.top, len(cand) // 2 or 1)
        seleccion = []
        for i, r in enumerate(cand[:n], 1):
            seleccion.append({**r, "rango": f"mejor_{i:02d}"})
        for i, r in enumerate(reversed(cand[-n:]), 1):
            seleccion.append({**r, "rango": f"peor_{i:02d}"})

    print(f"Pasada 2: escribiendo {len(seleccion)} GeoTIFF...")
    escritos, sin_geo = escribir_seleccion(modelo, ds, seleccion, device, usar_amp,
                                           args.umbral, geo, out_dir, args.batch_size)

    def percentiles(valores):
        v = np.array([x for x in valores if not math.isnan(x)])
        if not v.size:
            return {}
        return {"media": round(float(v.mean()), 4),
                "mediana": round(float(np.median(v)), 4),
                "p10": round(float(np.percentile(v, 10)), 4),
                "p90": round(float(np.percentile(v, 90)), 4)}

    sd = percentiles(r["soft_dice"] for r in cand)
    # IoU = 0 con quemado real: el empate que el soft Dice viene a romper
    iou_cero = [r for r in cand if r["px_reales"] > 0 and r["iou"] == 0]
    resumen = {
        "modelo": nombre_modelo, "split": args.split, "umbral": args.umbral,
        "criterio": "soft_dice",
        "teselas_de": args.teselas_de,   # None = mejores/peores propias
        "teselas": len(filas), "candidatas": len(cand),
        "soft_dice_por_tesela": sd,
        "iou_por_tesela": percentiles(r["iou"] for r in cand),
        "iou_cero": len(iou_cero),
        "iou_cero_binaria_vacia": sum(r["px_predichos"] == 0 for r in iou_cero),
        "exportadas": escritos,
    }
    with open(out_dir / "resumen_predicciones.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)

    print(f"\nSoft Dice por tesela ({len(cand)} candidatas): "
          f"mediana={sd['mediana']:.4f}  p10={sd['p10']:.4f}  p90={sd['p90']:.4f}")
    print(f"Teselas con quemado real e IoU = 0: {resumen['iou_cero']} "
          f"({resumen['iou_cero_binaria_vacia']} con la binaria vacía)")
    # cand está ordenado por soft Dice descendente; seleccion[-1] sería la peor_N
    for etiqueta, r in (("mejor", cand[0]), ("peor ", cand[-1])):
        print(f"  {etiqueta}: {r['nombre']} soft Dice={r['soft_dice']:.4f}  "
              f"IoU={r['iou']:.4f}")
    if sin_geo:
        print(f"AVISO: {len(sin_geo)} tesela(s) sin georreferenciación "
              f"(falta en {inv.name}); se escribieron sin crs/transform.")
    print(f"\n{escritos} GeoTIFF + ranking_{args.split}.csv en {out_dir}")


if __name__ == "__main__":
    main()
