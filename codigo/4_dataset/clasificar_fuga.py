"""
clasificar_fuga.py — Marca cada tesela de val/test como "limpia" o "contaminada"
según si comparte terreno y temporada con alguna tesela de train.

Contexto: el split de teselar_dataset.py reparte ZONAS (celdas de 0.5°) por el
centroide del evento, sin franja de separación. La imagen de un evento mide ~20 km
y puede salirse de su celda, así que una tesela de test puede cubrir el mismo
terreno que una de train. Este script no cambia el split: solo etiqueta cada
tesela, para medir después (evaluar_por_grupo.py) si los modelos rinden mejor
donde "ya vieron la respuesta".

Criterio (las dos condiciones a la vez):
  ESPACIAL  el rectángulo de la tesela se cruza con el de alguna tesela de train.
            Los rectángulos son exactos: el transform del evento padre más el
            offset (xi*224, yi*224) que codifica el nombre, la misma
            reconstrucción que inventario_teselas.py (verificada bit a bit).
  TEMPORAL  los intervalos dNBR de los dos eventos se cruzan. El intervalo de un
            evento es [fecha_inicio - DIAS_PRE, fecha_fin + DIAS_POST], las
            ventanas con que exportar_dataset_dnbr.py arma la imagen PRE y la
            POST. Si se cruzan, la cicatriz de un evento puede quedar marcada en
            la máscara del otro y sus imágenes POST pueden compartir escenas.

Tres definiciones anidadas (cicatriz ⊂ principal ⊂ territorio):
  territorio  espacial, sin importar la fecha: mismo terreno, aunque sea otro
              incendio de otro año. Mide "territorio no visto".
  principal   espacial + temporal: comparte terreno e imagen de la misma
              temporada con train.
  cicatriz    principal y además >= UMBRAL_CICATRIZ (10%) de los píxeles quemados
              de la tesela están marcados como quemados en la máscara de esa
              tesela de train: la MISMA cicatriz etiquetada en train y en test
              (p. ej. un incendio que el clustering partió en dos eventos). Es la
              fuga más directa y se mide con las máscaras padre.

Validación (2026-10): en pares de eventos test-train cercanos, las máscaras de la
misma temporada coinciden con IoU > 0.5 en ~19% de los pares; las de distinta
fecha, en 0%. O sea: "principal" incluye vecinos con otra cicatriz, y
"cicatriz" aísla los que comparten etiqueta.

Corre EN LOCAL: necesita los eventos padre (TANDA/images y TANDA/masks). Las teselas se leen
del zip que se sube a Colab (solo los nombres, no se descomprime), así que el
etiquetado corresponde exactamente a lo que vieron los modelos.

Salida: <TANDA>/dataset_teselado/fuga_teselas.csv, una fila por tesela de val y
test. Ese CSV es el que se sube al Drive para la sección 17 del notebook.

Uso:
    python codigo/4_dataset/clasificar_fuga.py
    python codigo/4_dataset/clasificar_fuga.py --umbral-cicatriz 0.10 --buffer-px 0
"""

import csv
import re
import sys
import argparse
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.errors import NotGeoreferencedWarning

warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)

RAIZ = Path(__file__).resolve().parents[2]
DATOS = RAIZ / "datos"
TANDA = DATOS / "procesados/imagenes_eventos/event_images_30m_20_4km"

CONFIG = {
    "ZIP": TANDA / "dataset_teselado.zip",
    "CARPETAS_PADRES": [TANDA / "images", TANDA / "images_no_HA"],
    "CARPETAS_MASCARAS": [TANDA / "masks", TANDA / "masks_no_HA"],
    "SPLIT_EVENTOS": TANDA / "dataset_teselado" / "split_eventos.csv",
    "CSV_EVENTOS": DATOS / "procesados/eventos/5.0_3.0_3/vichada/eventos.csv",
    # px quemados por tesela, solo para el resumen (opcional)
    "CSV_TESELAS": TANDA / "dataset_teselado" / "teselas_prithvi.csv",
    "SALIDA": TANDA / "dataset_teselado" / "fuga_teselas.csv",
    "TILE": 224,
    # ventanas del export de GEE (exportar_dataset_dnbr.py: DIAS_PRE / DIAS_POST)
    "DIAS_PRE": 40,
    "DIAS_POST": 40,
}

# resolución de la rejilla con que se mide qué fracción de la tesela queda
# cubierta por la UNIÓN de teselas de train (varias pueden cubrir partes distintas)
SUBCELDAS = 56          # 224 / 56 = celdas de 4 px

PATRON = re.compile(r"^(evento_\d+)_(\d+)_(\d+)\.tif$")
COLUMNAS = ["split", "nombre", "evento", "evento_id", "fecha_inicio", "fecha_fin",
            "px_quemados", "n_train_cruce", "n_train_cruce_temporada",
            "cobertura_temporada", "cobertura_cualquier_fecha", "dias_minimos",
            "eventos_train_temporada", "frac_quemado_visto_en_train",
            "contaminada_cicatriz", "contaminada_principal", "contaminada_territorio"]
DEFINICIONES = ["cicatriz", "principal", "territorio"]


# ----------------------------------------------------------------------------
# Lectura
# ----------------------------------------------------------------------------

def teselas_del_zip(ruta_zip):
    """[(split, nombre, evento, yi, xi)] de las imágenes del zip."""
    filas = []
    with zipfile.ZipFile(ruta_zip) as z:
        for n in z.namelist():
            p = n.split("/")
            if len(p) < 4 or p[-2] != "images":
                continue
            m = PATRON.match(p[-1])
            if m:
                filas.append((p[-3], p[-1], m.group(1), int(m.group(2)), int(m.group(3))))
    if not filas:
        sys.exit(f"No encontré teselas en {ruta_zip}")
    return filas


def transforms_padres(eventos, carpetas):
    """{evento: transform} del GeoTIFF padre de cada evento."""
    out = {}
    for ev in sorted(eventos):
        for c in carpetas:
            ruta = Path(c) / f"{ev}.tif"
            if ruta.exists():
                with rasterio.open(ruta) as s:
                    t = s.transform
                if abs(t.b) > 1e-12 or abs(t.d) > 1e-12:
                    sys.exit(f"{ruta}: transform con rotación, no soportado")
                out[ev] = t
                break
    faltan = sorted(set(eventos) - set(out))
    if faltan:
        sys.exit(f"Faltan {len(faltan)} eventos padre (ej. {faltan[:3]}) en {carpetas}")
    return out


def fechas_eventos(split_eventos, csv_eventos):
    """{evento: (evento_id, fecha_inicio, fecha_fin)} vía split_eventos.csv."""
    sp = pd.read_csv(split_eventos)
    ev = pd.read_csv(csv_eventos, parse_dates=["fecha_inicio", "fecha_fin"])
    d = sp.merge(ev[["evento_id", "fecha_inicio", "fecha_fin"]], on="evento_id", how="left")
    if d["fecha_inicio"].isna().any():
        malos = d.loc[d["fecha_inicio"].isna(), "evento_id"].tolist()[:5]
        sys.exit(f"Eventos sin fecha en {csv_eventos}: {malos}")
    return {Path(a).stem: (int(e), fi, ff)
            for a, e, fi, ff in zip(d["archivo"], d["evento_id"],
                                    d["fecha_inicio"], d["fecha_fin"])}


# ----------------------------------------------------------------------------
# Geometría y tiempo
# ----------------------------------------------------------------------------

def rectangulos(teselas, transforms, tile, buffer_px=0):
    """Arreglo (n, 4) con xmin, xmax, ymin, ymax de cada tesela, en grados.

    buffer_px > 0 agranda cada rectángulo esa cantidad de píxeles por lado, para
    contar también como cruce a las teselas vecinas a menos de esa distancia."""
    r = np.empty((len(teselas), 4))
    for i, (_, _, ev, yi, xi) in enumerate(teselas):
        t = transforms[ev]
        x0 = t.c + t.a * (xi * tile - buffer_px)
        x1 = t.c + t.a * ((xi + 1) * tile + buffer_px)
        y0 = t.f + t.e * (yi * tile - buffer_px)          # t.e < 0: y0 es el borde norte
        y1 = t.f + t.e * ((yi + 1) * tile + buffer_px)
        r[i] = (min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1))
    return r


def cruces(rect, rects, eps):
    """Máscara de los rects que se cruzan con rect con área > 0 (tocarse por el
    borde no cuenta: dos teselas vecinas de un mismo evento comparten borde)."""
    return ((rects[:, 0] < rect[1] - eps) & (rects[:, 1] > rect[0] + eps) &
            (rects[:, 2] < rect[3] - eps) & (rects[:, 3] > rect[2] + eps))


def cobertura(rect, otros, n=SUBCELDAS):
    """Fracción del área de rect cubierta por la unión de los rectángulos otros,
    medida sobre una rejilla de n x n celdas (centro de cada celda)."""
    if len(otros) == 0:
        return 0.0
    xs = rect[0] + (np.arange(n) + 0.5) * (rect[1] - rect[0]) / n
    ys = rect[2] + (np.arange(n) + 0.5) * (rect[3] - rect[2]) / n
    cubierta = np.zeros((n, n), dtype=bool)
    for o in otros:
        cx = (xs > o[0]) & (xs < o[1])
        cy = (ys > o[2]) & (ys < o[3])
        cubierta |= cy[:, None] & cx[None, :]
    return float(cubierta.mean())


def intervalo_dnbr(fi, ff, dias_pre, dias_post):
    """[inicio, fin] (en días) de lo que abarca la etiqueta dNBR de un evento."""
    return (fi - pd.Timedelta(days=dias_pre)).toordinal(), \
           (ff + pd.Timedelta(days=dias_post)).toordinal()


def separacion_dias(lo_a, hi_a, lo_b, hi_b):
    """0 si los intervalos se cruzan; si no, los días que los separan."""
    return np.maximum(0, np.maximum(lo_a - hi_b, lo_b - hi_a))


class Mascaras:
    """Máscaras padre bajo demanda, con caché (cada una pesa ~0.5 MB)."""

    def __init__(self, carpetas):
        self.carpetas = [Path(c) for c in carpetas]
        self.cache = {}

    def __call__(self, evento):
        if evento not in self.cache:
            for c in self.carpetas:
                ruta = c / f"{evento}.tif"
                if ruta.exists():
                    with rasterio.open(ruta) as s:
                        self.cache[evento] = s.read(1) > 0
                    break
            else:
                sys.exit(f"Falta la máscara padre de {evento} en {self.carpetas}")
        return self.cache[evento]


def frac_quemado_visto(i, otros, teselas, transforms, rect, mascaras, tile):
    """Fracción de los píxeles quemados de la tesela i que están marcados como
    quemados en alguna de las teselas de train `otros`.

    Se muestrea la máscara de cada tesela de train en los centros de píxel de la
    tesela i (vecino más cercano; los dos eventos están a la misma resolución),
    solo dentro del rectángulo de esa tesela de train: lo de fuera no se vio."""
    _, _, ev, yi, xi = teselas[i]
    propia = mascaras(ev)[yi * tile:(yi + 1) * tile, xi * tile:(xi + 1) * tile]
    if propia.sum() == 0 or len(otros) == 0:
        return 0.0
    t = transforms[ev]
    cols = xi * tile + np.arange(propia.shape[1]) + 0.5
    filas = yi * tile + np.arange(propia.shape[0]) + 0.5
    xs = t.c + t.a * cols                    # centros de píxel en grados
    ys = t.f + t.e * filas
    visto = np.zeros_like(propia)
    for j in otros:
        r = rect[j]
        cx = (xs > r[0]) & (xs < r[1])
        cy = (ys > r[2]) & (ys < r[3])
        if not cx.any() or not cy.any():
            continue
        _, _, ev_j, _, _ = teselas[j]
        tj, mj = transforms[ev_j], mascaras(ev_j)
        cc = np.floor((xs[cx] - tj.c) / tj.a).astype(int)
        rr = np.floor((ys[cy] - tj.f) / tj.e).astype(int)
        cc = np.clip(cc, 0, mj.shape[1] - 1)
        rr = np.clip(rr, 0, mj.shape[0] - 1)
        visto[np.ix_(cy, cx)] |= mj[np.ix_(rr, cc)]
    return float((propia & visto).sum() / propia.sum())


# ----------------------------------------------------------------------------
# Clasificación
# ----------------------------------------------------------------------------

def clasificar(teselas, transforms, fechas, cfg, umbral_cicatriz=0.10, buffer_px=0,
               px_quemados=None, mascaras=None):
    tile = cfg["TILE"]
    rect = rectangulos(teselas, transforms, tile)
    rect_buf = rectangulos(teselas, transforms, tile, buffer_px) if buffer_px else rect
    # tolerancia: una décima de píxel, en grados
    eps = abs(next(iter(transforms.values())).a) * 0.1

    lo = np.empty(len(teselas), dtype=np.int64)
    hi = np.empty(len(teselas), dtype=np.int64)
    for i, (_, _, ev, _, _) in enumerate(teselas):
        _, fi, ff = fechas[ev]
        lo[i], hi[i] = intervalo_dnbr(fi, ff, cfg["DIAS_PRE"], cfg["DIAS_POST"])

    split = np.array([t[0] for t in teselas])
    evento = np.array([t[2] for t in teselas])
    idx_train = np.where(split == "train")[0]
    r_train = rect[idx_train]

    filas = []
    for i in np.where(np.isin(split, ["val", "test"]))[0]:
        cruza = cruces(rect_buf[i], r_train, eps)
        j = idx_train[cruza]
        sep = separacion_dias(lo[i], hi[i], lo[j], hi[j])
        misma = j[sep == 0]
        cob_temp = cobertura(rect[i], rect[misma])
        cob_total = cobertura(rect[i], rect[j])
        visto = (frac_quemado_visto(i, misma, teselas, transforms, rect, mascaras, tile)
                 if mascaras is not None else float("nan"))
        ev_i = teselas[i][2]
        eid, fi, ff = fechas[ev_i]
        nombre = teselas[i][1]
        filas.append({
            "split": split[i], "nombre": nombre, "evento": ev_i, "evento_id": eid,
            "fecha_inicio": fi.date().isoformat(), "fecha_fin": ff.date().isoformat(),
            "px_quemados": (px_quemados or {}).get(Path(nombre).stem, ""),
            "n_train_cruce": int(len(j)),
            "n_train_cruce_temporada": int(len(misma)),
            "cobertura_temporada": round(cob_temp, 4),
            "cobertura_cualquier_fecha": round(cob_total, 4),
            "dias_minimos": int(sep.min()) if len(sep) else "",
            "eventos_train_temporada": " ".join(sorted(set(evento[misma]))),
            "frac_quemado_visto_en_train": round(visto, 4),
            # con buffer, "cruce" incluye vecinas cercanas aunque no cubran área
            "contaminada_principal": int(len(misma) > 0),
            "contaminada_cicatriz": int(len(misma) > 0 and visto >= umbral_cicatriz),
            "contaminada_territorio": int(len(j) > 0),
        })
    return filas


def resumen(filas):
    df = pd.DataFrame(filas)
    lineas = []
    for sp in ("val", "test"):
        d = df[df["split"] == sp]
        if d.empty:
            continue
        px = pd.to_numeric(d["px_quemados"], errors="coerce")
        lineas.append(f"\n{sp}: {len(d)} teselas"
                      + (f", {int(px.sum())} px quemados" if px.notna().all() else ""))
        for defi in DEFINICIONES:
            c = d[f"contaminada_{defi}"] == 1
            txt = f"  {defi:<11} contaminadas: {c.sum():5d} ({c.mean():6.1%} de las teselas"
            if px.notna().all() and px.sum() > 0:
                txt += f", {px[c].sum() / px.sum():6.1%} de los px quemados"
            lineas.append(txt + ")")
    return "\n".join(lineas)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--zip", default=str(CONFIG["ZIP"]))
    ap.add_argument("--salida", default=str(CONFIG["SALIDA"]))
    ap.add_argument("--umbral-cicatriz", type=float, default=0.10,
                    help="fracción de los píxeles quemados de la tesela que deben estar "
                         "marcados como quemados en train (misma temporada) para la "
                         "definición 'cicatriz' (def: 0.10)")
    ap.add_argument("--buffer-px", type=int, default=0,
                    help="cuenta como cruce también a las teselas de train a menos de "
                         "N píxeles (def: 0 = solo superposición)")
    args = ap.parse_args()

    teselas = teselas_del_zip(args.zip)
    eventos = {t[2] for t in teselas}
    print(f"Teselas en el zip: {len(teselas)} "
          + " ".join(f"{s}={sum(t[0] == s for t in teselas)}" for s in ("train", "val", "test")))
    transforms = transforms_padres(eventos, CONFIG["CARPETAS_PADRES"])
    fechas = fechas_eventos(CONFIG["SPLIT_EVENTOS"], CONFIG["CSV_EVENTOS"])
    faltan = eventos - set(fechas)
    if faltan:
        sys.exit(f"Eventos sin fila en split_eventos.csv: {sorted(faltan)[:5]}")

    px_q = None
    if Path(CONFIG["CSV_TESELAS"]).exists():
        t = pd.read_csv(CONFIG["CSV_TESELAS"])
        px_q = dict(zip(t["nombre"], t["px_quemados"]))

    print(f"Intervalo dNBR por evento: [inicio - {CONFIG['DIAS_PRE']} d, "
          f"fin + {CONFIG['DIAS_POST']} d]  |  cicatriz: >= "
          f"{args.umbral_cicatriz:.0%} del quemado visto en train  |  buffer: {args.buffer_px} px")
    filas = clasificar(teselas, transforms, fechas, CONFIG, args.umbral_cicatriz,
                       args.buffer_px, px_q, Mascaras(CONFIG["CARPETAS_MASCARAS"]))

    salida = Path(args.salida)
    salida.parent.mkdir(parents=True, exist_ok=True)
    with open(salida, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNAS)
        w.writeheader()
        w.writerows(filas)
    print(resumen(filas))
    print(f"\nEscrito: {salida}  ({len(filas)} filas)")
    print("Súbelo a la carpeta del Drive junto al zip: lo usa la sección 17 del notebook.")


if __name__ == "__main__":
    main()
