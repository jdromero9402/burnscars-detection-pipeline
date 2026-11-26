"""
teselar_dataset.py — Teselado del dataset imagen-máscara para segmentación de áreas quemadas.

Toma los GeoTIFF exportados de GEE (carpetas images/ y masks/ para los eventos
CON área quemada, images_no_HA/ y masks_no_HA/ para los NEGATIVOS —eventos cuya
máscara es todo ceros—, archivos `evento_XXXX.tif` emparejados por nombre), hace
el split a nivel de ZONA GEOGRÁFICA, recorta cada imagen al múltiplo de TILE más
cercano, la tesela en cuadros de TILE x TILE y filtra las teselas con
poca/ninguna área quemada según un umbral parametrizable.

Reglas de diseño (ver docs/decisiones-tesis.md):
- El split se decide por ZONA antes de teselar: se reparten zonas enteras, no
  eventos sueltos. Dos eventos vecinos comparten paisaje, fenología y sensor; si
  uno cae en train y otro en test el modelo se evalúa casi sobre lo mismo que
  entrenó (fuga espacial). Repartiendo zonas, test mide generalización a
  territorio no visto, que es justo lo que compara la tesis (U-Net vs Prithvi).
- Dos modos de zonificación (MODO_ZONA):
    "rejilla"   -> celda de TAM_CELDA grados: id = f"{floor(lat/t)}_{floor(lon/t)}"
    "municipio" -> CODIGO_MUNICIPIO del CSV de eventos (más interpretable para
                   la tesis: "entrenado en Cumaribo, evaluado en La Primavera").
- Solape SOLO en las teselas de train de eventos QUEMADOS (aumento de datos).
  Val y test siempre sin solape (métricas honestas: cada píxel se evalúa una
  vez). Los negativos nunca llevan solape: sobran y no aportan variedad.
- Los negativos se submuestrean hasta PROP_NEGATIVOS_OBJETIVO de teselas.
- NEGATIVOS_EN_TEST decide si el test lleva negativos o queda solo con teselas
  de eventos quemados (comparabilidad con el benchmark previo y la literatura).
- Imagen y máscara se recortan y teselan con exactamente la misma grilla.

Salidas:
- train/, val/, test/        con subcarpetas images/ y masks/ (teselas .tif).
- split_eventos.csv          : evento_id, zona, conjunto (+ archivo y tipo).
- tiling_log.csv             : una fila por evento procesado (trazabilidad).
- tiling_reporte.csv         : agregados por conjunto y globales.
- eventos_excluidos.csv      : eventos sin coordenadas/zona en el CSV de eventos.

Se corre sin argumentos editando el bloque CONFIG. Reejecutable: los eventos ya
presentes en tiling_log.csv se saltan (idempotente).
"""

import os
import csv
import sys
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window, transform as ventana_transform

# ----------------------------------------------------------------------------
# CONFIG (editar aquí)
# ----------------------------------------------------------------------------
RAIZ = Path(__file__).resolve().parents[2]
DATOS = RAIZ / "datos"

# Tanda de imagenes exportadas de GEE sobre la que se trabaja.
# Los nombres internos images/ y masks/ NO se traducen: son la interfaz que
# consumen dataset.py, stats.py y el notebook de Colab.
TANDA = DATOS / "procesados/imagenes_eventos/event_images_30m_20_4km"

CONFIG = {
    # Entradas: carpetas planas con evento_XXXX.tif emparejados por nombre
    "CARPETA_IMAGES": TANDA / "images",
    "CARPETA_MASKS": TANDA / "masks",

    # Entradas NEGATIVAS: mismos nombres de archivo, eventos con 0 ha quemadas
    # (máscara todo ceros). Sirven para equilibrar el dataset.
    "USAR_NEGATIVOS": True,
    "CARPETA_IMAGES_NEG": TANDA / "images_no_HA",
    "CARPETA_MASKS_NEG": TANDA / "masks_no_HA",

    # Salida
    "CARPETA_SALIDA": TANDA / "dataset_teselado",

    # CSV de eventos (fuente de coordenadas/municipio para el split por zona).
    # Incluye TODOS los eventos, con y sin quemadura.
    "CSV_EVENTOS": DATOS / "procesados/eventos/5.0_3.0_3/vichada/eventos.csv",

    # Teselado
    "TILE": 224,                 # lado de la tesela en píxeles
    "SOLAPE_TRAIN": False,        # activar solape SOLO en train (y solo positivos)
    "STRIDE_TRAIN": 224,         # paso en train si SOLAPE_TRAIN (112 = 50% solape)
                                 #   con TILE=224 y recorte a 448 -> grid 3x3 = 9 teselas
    # val/test siempre sin solape (stride = TILE); negativos, nunca solape

    # Filtro de teselas "vacías" (poca área quemada)
    # Una tesela se CONSERVA si la fracción de píxeles quemados en su máscara
    # es >= UMBRAL_QUEMADO. Con 0.0 se conservan todas; p.ej. 0.005 = 0.5%.
    # OJO: el umbral es una FRACCIÓN, así que su equivalente en hectáreas depende
    # de la resolución del export (ESCALA en exportar_dataset_dnbr.py):
    #   tesela 224x224 a 30 m -> 50176 px x 0.09 ha = 4515.8 ha
    #   0.00222 -> ~10 ha mínimas por tesela   (equivale a 0.005 cuando se
    #   exportaba a 20 m, donde la misma tesela cubría 2007 ha)
    "UMBRAL_QUEMADO": 0.00222,
    # Fracción de teselas vacías (por debajo del umbral) que se conservan igual,
    # para no dejar el modelo sin ejemplos negativos. 0.0 = descartar todas las
    # vacías; 0.1 = conservar el 10% de las vacías (elegidas al azar).
    # OJO: solo aplica a los eventos QUEMADOS. Los eventos negativos se gobiernan
    # con PROP_NEGATIVOS_OBJETIVO (si no, se filtrarían dos veces).
    "FRAC_VACIAS_CONSERVAR": 1.0,

    # Split por ZONA geográfica (sustituye al split aleatorio por evento)
    "MODO_ZONA": "rejilla",      # "rejilla" | "municipio"
    "TAM_CELDA": 0.5,            # lado de la celda en grados (solo MODO_ZONA="rejilla")
    "PROP_TRAIN": 0.70,
    "PROP_VAL": 0.15,
    "PROP_TEST": 0.15,           # (train+val+test debe sumar 1.0)
    "SEMILLA": 42,               # semilla fija -> split reproducible

    # Negativos
    # Proporción objetivo de teselas negativas sobre el total del dataset.
    # 0.35 = de cada 100 teselas, 35 vienen de eventos sin quemadura.
    "PROP_NEGATIVOS_OBJETIVO": 0.35,
    # False -> los negativos solo van a train y val; test queda con teselas de
    # eventos quemados (comparable con el benchmark previo y la literatura).
    "NEGATIVOS_EN_TEST": False,

    # Filtro de NaN (huecos del export HLS por falta de escena o máscara de nubes)
    # Una tesela se descarta si la fracción de píxeles con NaN (en cualquier banda)
    # supera MAX_FRAC_NAN. Las conservadas se imputan con la media por banda.
    #   0.0  -> descartar toda tesela con cualquier NaN (más estricto)
    #   0.2  -> conservar teselas con <=20% NaN imputando el resto
    "MAX_FRAC_NAN": 0.3,

    # NoData: teselas de imagen totalmente NoData/cero se descartan siempre
    "NODATA_VALOR": 0,           # valor a tratar como NoData en la imagen (None para ignorar)
}

# Columnas del tiling_log.csv. 'tipo' y 'zona' se añadieron con el split por zona;
# los logs viejos se migran solos (ver asegurar_cabecera_log).
CAMPOS_LOG = ["evento", "evento_id", "tipo", "zona", "conjunto", "estado",
              "teselas_guardadas", "teselas_quemadas", "teselas_vacias_totales",
              "teselas_vacias_conservadas", "teselas_nodata",
              "teselas_nan_descartadas", "teselas_nan_imputadas",
              "frac_px_quemados", "px_quemados", "px_totales"]

CONJUNTOS = ("train", "val", "test")


# ----------------------------------------------------------------------------
# Utilidades
# ----------------------------------------------------------------------------

def emparejar_eventos(dir_img: Path, dir_msk: Path, etiqueta=""):
    """Lista de nombres de archivo presentes en AMBAS carpetas."""
    if not dir_img.exists() or not dir_msk.exists():
        return []
    imgs = {p.name for p in dir_img.glob("*.tif")}
    msks = {p.name for p in dir_msk.glob("*.tif")}
    comunes = sorted(imgs & msks)
    solo_img = imgs - msks
    solo_msk = msks - imgs
    pre = f"{etiqueta} " if etiqueta else ""
    if solo_img:
        print(f"  ! {len(solo_img)} {pre}imagen(es) sin máscara (ignoradas): "
              f"{sorted(solo_img)[:3]}{'...' if len(solo_img) > 3 else ''}")
    if solo_msk:
        print(f"  ! {len(solo_msk)} {pre}máscara(s) sin imagen (ignoradas): "
              f"{sorted(solo_msk)[:3]}{'...' if len(solo_msk) > 3 else ''}")
    return comunes


def id_desde_nombre(nombre):
    """'evento_0123.tif' -> 123. Devuelve None si el nombre no sigue el patrón.
    Se parsea el número en vez de reconstruir el nombre con f'{id:04d}' porque
    los evento_id de 5 dígitos (p.ej. 12854) no llevan relleno y el emparejado
    por texto fallaría."""
    tallo = Path(nombre).stem
    if "_" not in tallo:
        return None
    cola = tallo.rsplit("_", 1)[1]
    try:
        return int(cola)
    except ValueError:
        return None


def asignar_zona(lat, lon, tam_celda):
    """Celda de la rejilla que contiene el punto. Con tam_celda=0.5 grados la
    celda mide ~55 km de lado en el ecuador, suficiente para que dos eventos de
    celdas distintas no compartan paisaje."""
    cy = math.floor(lat / tam_celda)
    cx = math.floor(lon / tam_celda)
    return f"{cy}_{cx}"


def cargar_tabla_eventos(cfg):
    """Lee el CSV de eventos y devuelve {evento_id: zona}.
    CODIGO_MUNICIPIO se lee SIEMPRE como texto: si no, pandas lo vuelve float y
    pierde los ceros iniciales, rompiendo el cruce."""
    ruta = Path(cfg["CSV_EVENTOS"])
    if not ruta.exists():
        sys.exit(f"No existe el CSV de eventos: {ruta}")
    df = pd.read_csv(ruta, dtype={"CODIGO_MUNICIPIO": str})

    modo = cfg["MODO_ZONA"]
    if modo not in ("rejilla", "municipio"):
        sys.exit(f"MODO_ZONA no válido: {modo!r} (usa 'rejilla' o 'municipio')")

    requeridas = {"rejilla": ["evento_id", "centroide_lat", "centroide_lon"],
                  "municipio": ["evento_id", "CODIGO_MUNICIPIO"]}[modo]
    faltan = [c for c in requeridas if c not in df.columns]
    if faltan:
        sys.exit(f"Al CSV de eventos le faltan columnas {faltan} para MODO_ZONA={modo}")

    zonas = {}
    for _, r in df.iterrows():
        try:
            eid = int(r["evento_id"])
        except (TypeError, ValueError):
            continue
        if modo == "rejilla":
            lat, lon = r["centroide_lat"], r["centroide_lon"]
            if pd.isna(lat) or pd.isna(lon):
                continue          # sin coordenadas -> se excluye, no se adivina
            zonas[eid] = asignar_zona(float(lat), float(lon), cfg["TAM_CELDA"])
        else:
            cod = r["CODIGO_MUNICIPIO"]
            if pd.isna(cod) or str(cod).strip() == "":
                continue
            zonas[eid] = str(cod).strip()
    return zonas


def mapear_zonas(archivos, zonas_por_id):
    """archivos -> {archivo: (evento_id, zona)} y lista de excluidos.
    Un evento sin fila en el CSV, sin coordenadas o con nombre no parseable se
    excluye: adivinar la zona contaminaría el split."""
    mapa, excluidos = {}, []
    for nombre in archivos:
        eid = id_desde_nombre(nombre)
        if eid is None:
            excluidos.append((nombre, "", "nombre_no_parseable"))
            continue
        zona = zonas_por_id.get(eid)
        if zona is None:
            excluidos.append((nombre, eid, "sin_coordenadas_en_csv"))
            continue
        mapa[nombre] = (eid, zona)
    return mapa, excluidos


def split_por_zona(zona_por_archivo, cfg, ocupacion_previa=None, garantizar_cobertura=True):
    """Reparte ZONAS ENTERAS en train/val/test. Devuelve {zona: conjunto}.

    No es un shuffle puro: las zonas tienen tamaños muy distintos (Cumaribo
    concentra la mayoría de eventos) y un sorteo plano puede dejar test con el
    40% de los eventos o con uno solo. Se ordenan de mayor a menor (desempate
    aleatorio con semilla fija) y cada zona va al conjunto con mayor déficit
    frente a su objetivo: ninguna zona se parte y las proporciones se respetan.
    `ocupacion_previa` permite añadir zonas nuevas a un split ya existente sin
    desbalancearlo."""
    props = {"train": cfg["PROP_TRAIN"], "val": cfg["PROP_VAL"], "test": cfg["PROP_TEST"]}
    assert abs(sum(props.values()) - 1.0) < 1e-6, \
        "PROP_TRAIN + PROP_VAL + PROP_TEST debe sumar 1.0"

    conteo = {}
    for _, zona in zona_por_archivo.values():
        conteo[zona] = conteo.get(zona, 0) + 1

    zonas = sorted(conteo)
    random.Random(cfg["SEMILLA"]).shuffle(zonas)     # desempate reproducible
    zonas.sort(key=lambda z: -conteo[z])             # sort estable: mantiene el desempate

    actual = dict(ocupacion_previa or {c: 0 for c in CONJUNTOS})
    total = sum(conteo.values()) + sum(actual.values())
    objetivo = {c: total * props[c] for c in CONJUNTOS}

    asignacion = {}
    for z in zonas:
        c = max(CONJUNTOS, key=lambda k: objetivo[k] - actual[k])
        asignacion[z] = c
        actual[c] += conteo[z]

    if garantizar_cobertura:
        _garantizar_cobertura(asignacion, conteo, objetivo, actual, props)
    return asignacion


def _garantizar_cobertura(asignacion, conteo, objetivo, actual, props):
    """Con pocas zonas (típico de MODO_ZONA='municipio') el reparto voraz puede
    dejar val o test SIN zonas: con 3 zonas y 70/15/15, las dos primeras se van a
    train y la tercera rompe el empate a favor de val. Un conjunto vacío hace
    inservible la evaluación, así que se repara moviendo una zona desde el
    conjunto más excedido: se elige la zona de tamaño más cercano al objetivo del
    conjunto vacío, para no llevarse el grueso de los datos."""
    for c in CONJUNTOS:
        if props[c] <= 0:
            continue
        if any(v == c for v in asignacion.values()):
            continue
        donantes = [k for k in CONJUNTOS
                    if k != c and sum(1 for v in asignacion.values() if v == k) >= 2]
        if not donantes:
            print(f"  ! El conjunto '{c}' quedó SIN zonas y no hay de dónde mover "
                  f"(hay {len(asignacion)} zona(s)). Baja TAM_CELDA, usa MODO_ZONA="
                  f"'rejilla' o revisa las proporciones.")
            continue
        donante = max(donantes, key=lambda k: actual[k] - objetivo[k])
        zonas_donante = [z for z, v in asignacion.items() if v == donante]
        z = min(zonas_donante, key=lambda z: abs(conteo[z] - objetivo[c]))
        asignacion[z] = c
        actual[donante] -= conteo[z]
        actual[c] += conteo[z]
        print(f"  ! '{c}' se quedó sin zonas en el reparto voraz; se le movió la "
              f"zona {z} ({conteo[z]} evento(s)) desde '{donante}'.")


def posiciones_tesela(dim, tile, stride):
    """Posiciones de inicio (0-based) para cubrir dim con ventanas de tile y paso stride.
    Como se recorta a múltiplo de tile, esto cubre exacto sin sobrar."""
    pos = list(range(0, dim - tile + 1, stride))
    return pos


def cargar_geotiff(path):
    with rasterio.open(path) as src:
        arr = src.read()                # (bands, H, W)
        perfil = src.profile
    return arr, perfil


def recortar_multiplo(arr, tile):
    """Recorta (por arriba-izquierda) a la mayor dimensión múltiplo de tile.
    arr puede ser (bands, H, W) o (H, W)."""
    if arr.ndim == 3:
        _, h, w = arr.shape
        h2, w2 = (h // tile) * tile, (w // tile) * tile
        return arr[:, :h2, :w2]
    else:
        h, w = arr.shape
        h2, w2 = (h // tile) * tile, (w // tile) * tile
        return arr[:h2, :w2]


# ----------------------------------------------------------------------------
# Procesamiento de un evento
# ----------------------------------------------------------------------------

def fila_vacia(nombre, eid, tipo, zona, conjunto, estado):
    """Fila de log sin teselas (descartes y errores)."""
    return {"evento": nombre, "evento_id": eid, "tipo": tipo, "zona": zona,
            "conjunto": conjunto, "estado": estado,
            "teselas_guardadas": 0, "teselas_quemadas": 0,
            "teselas_vacias_totales": 0, "teselas_vacias_conservadas": 0,
            "teselas_nodata": 0, "teselas_nan_descartadas": 0,
            "teselas_nan_imputadas": 0, "frac_px_quemados": 0.0,
            "px_quemados": 0, "px_totales": 0}


def procesar_evento(nombre, eid, zona, conjunto, tipo, cfg, dirs, rng):
    """Tesela un evento y escribe sus teselas. Devuelve dict con conteos.
    tipo: 'positivo' (evento quemado) o 'negativo' (evento sin área quemada)."""
    if tipo == "negativo":
        dir_img, dir_msk = dirs["img_in_neg"], dirs["msk_in_neg"]
    else:
        dir_img, dir_msk = dirs["img_in"], dirs["msk_in"]
    tile = cfg["TILE"]

    img, perfil_img = cargar_geotiff(dir_img / nombre)
    msk, perfil_msk = cargar_geotiff(dir_msk / nombre)

    # máscara: asegurar 2D (bands, H, W) -> (H, W)
    if msk.ndim == 3:
        msk = msk[0]

    # recorte a múltiplo del tile (misma grilla para ambas)
    img = recortar_multiplo(img, tile)
    msk = recortar_multiplo(msk, tile)
    _, H, W = img.shape

    if H < tile or W < tile:
        return fila_vacia(nombre, eid, tipo, zona, conjunto, "descartado_pequeno")

    # stride según conjunto y tipo. El solape es aumento de datos para la clase
    # escasa (quemado); replicar negativos solo agrandaría el desbalance.
    if conjunto == "train" and cfg["SOLAPE_TRAIN"] and tipo == "positivo":
        stride = cfg["STRIDE_TRAIN"]
    else:
        stride = tile  # sin solape

    ys = posiciones_tesela(H, tile, stride)
    xs = posiciones_tesela(W, tile, stride)

    dir_img_out = dirs["out"] / conjunto / "images"
    dir_msk_out = dirs["out"] / conjunto / "masks"
    dir_img_out.mkdir(parents=True, exist_ok=True)
    dir_msk_out.mkdir(parents=True, exist_ok=True)

    base = Path(nombre).stem  # evento_XXXX

    n_quemadas = 0
    n_vacias = 0
    n_vacias_conservadas = 0
    n_nodata = 0
    n_nan_descartadas = 0   # teselas descartadas por exceso de NaN
    n_nan_imputadas = 0     # teselas conservadas a las que se imputaron NaN
    n_guardadas = 0
    px_quemados = 0      # píxeles quemados sumados sobre las teselas GUARDADAS
    px_totales = 0       # píxeles totales sumados sobre las teselas GUARDADAS

    umbral = cfg["UMBRAL_QUEMADO"]
    nodata = cfg["NODATA_VALOR"]
    max_frac_nan = cfg["MAX_FRAC_NAN"]

    for yi, y in enumerate(ys):
        for xi, x in enumerate(xs):
            img_t = img[:, y:y + tile, x:x + tile]
            msk_t = msk[y:y + tile, x:x + tile]

            # --- Filtro de NaN (huecos del export HLS: falta de escena / Fmask) ---
            # Una tesela con demasiados NaN es de baja calidad -> se descarta.
            # Se mide sobre la unión de bandas: un píxel cuenta como NaN si le
            # falta el dato en CUALQUIER banda (esa columna espectral queda coja).
            nan_pixel = np.isnan(img_t).any(axis=0)     # (H,W) True si algún NaN
            frac_nan = float(nan_pixel.mean())
            if frac_nan > max_frac_nan:
                n_nan_descartadas += 1
                continue
            # tesela conservada: imputar los NaN que queden (si los hay) con la
            # media por banda DE ESA tesela (calculada ignorando NaN). Neutro:
            # no inventa señal, y tras el z-score queda cerca de 0.
            if frac_nan > 0:
                img_t = img_t.copy()  # no mutar el array del evento
                for b in range(img_t.shape[0]):
                    banda = img_t[b]
                    mask_b = np.isnan(banda)
                    if mask_b.any():
                        media_b = np.nanmean(banda)
                        if np.isnan(media_b):      # banda entera NaN (raro)
                            media_b = 0.0
                        banda[mask_b] = media_b
                n_nan_imputadas += 1

            # descartar teselas de imagen totalmente NoData/cero
            if nodata is not None and np.all(img_t == nodata):
                n_nodata += 1
                continue

            frac_quemado = float((msk_t > 0).mean())
            es_quemada = frac_quemado >= umbral

            if es_quemada:
                n_quemadas += 1
                guardar = True
            else:
                n_vacias += 1
                if tipo == "negativo":
                    # el cupo de negativos ya se decidió por evento
                    # (PROP_NEGATIVOS_OBJETIVO): no se vuelve a sortear aquí.
                    n_vacias_conservadas += 1
                    guardar = True
                elif rng.random() < cfg["FRAC_VACIAS_CONSERVAR"]:
                    # conservar una fracción de las vacías al azar
                    n_vacias_conservadas += 1
                    guardar = True
                else:
                    guardar = False

            if not guardar:
                continue

            suf = f"_{yi}_{xi}"
            # transform de la tesela = ventana (x, y) sobre el evento padre. Se
            # usa el offset real en píxeles, no yi/xi*tile: con SOLAPE_TRAIN el
            # paso es STRIDE_TRAIN y el índice de grilla no da la posición.
            win = Window(x, y, tile, tile)
            t_img = ventana_transform(win, perfil_img["transform"])
            t_msk = ventana_transform(win, perfil_msk["transform"])
            _escribir_tesela(dir_img_out / f"{base}{suf}.tif", img_t, perfil_img, t_img)
            _escribir_tesela(dir_msk_out / f"{base}{suf}.tif", msk_t[np.newaxis, :, :], perfil_msk, t_msk)
            n_guardadas += 1
            px_quemados += int((msk_t > 0).sum())
            px_totales += msk_t.size

    # fracción media de píxeles quemados sobre las teselas guardadas del evento.
    # Es el desbalance a nivel de PÍXEL (distinto del de tesela): mide qué % del
    # terreno que verá el modelo está realmente quemado. Gobierna la elección de
    # la función de pérdida (Dice/Focal vs BCE).
    frac_px_quemados = round(px_quemados / px_totales, 6) if px_totales else 0.0

    return {
        "evento": nombre, "evento_id": eid, "tipo": tipo, "zona": zona,
        "conjunto": conjunto, "estado": "ok",
        "teselas_guardadas": n_guardadas,
        "teselas_quemadas": n_quemadas,
        "teselas_vacias_totales": n_vacias,
        "teselas_vacias_conservadas": n_vacias_conservadas,
        "teselas_nodata": n_nodata,
        "teselas_nan_descartadas": n_nan_descartadas,
        "teselas_nan_imputadas": n_nan_imputadas,
        "frac_px_quemados": frac_px_quemados,
        "px_quemados": px_quemados,
        "px_totales": px_totales,
    }


def _escribir_tesela(path, arr, perfil_base, transform):
    """Escribe una tesela GeoTIFF georreferenciada. arr = (bands, tile, tile).
    Preserva dtype/crs/nodata; transform es el de la ventana sobre el evento
    padre, así la tesela cae en su sitio en QGIS. El DataLoader solo lee los
    píxeles, de modo que el transform no afecta el entrenamiento."""
    perfil = {k: v for k, v in perfil_base.items()
              if k in {"driver", "dtype", "crs", "nodata"}}
    perfil.update(count=arr.shape[0], height=arr.shape[1], width=arr.shape[2],
                  transform=transform)
    with rasterio.open(path, "w", **perfil) as dst:
        dst.write(arr)


# ----------------------------------------------------------------------------
# Logs
# ----------------------------------------------------------------------------

def asegurar_cabecera_log(log_path):
    """Migra un tiling_log.csv viejo (sin las columnas tipo/evento_id/zona) al
    formato nuevo, rellenando 'positivo' en tipo. Así una tanda a medio teselar
    sigue siendo reejecutable tras el cambio de split."""
    if not log_path.exists() or os.path.getsize(log_path) == 0:
        return
    with open(log_path, newline="", encoding="utf-8") as f:
        lector = csv.DictReader(f)
        campos = lector.fieldnames or []
        if all(c in campos for c in CAMPOS_LOG):
            return
        filas = list(lector)
    print(f"  Migrando {log_path.name} al formato nuevo (columnas tipo/zona/evento_id)")
    for fila in filas:
        fila.setdefault("evento_id", id_desde_nombre(fila.get("evento", "")) or "")
        fila.setdefault("tipo", "positivo")
        fila.setdefault("zona", "")
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CAMPOS_LOG, extrasaction="ignore")
        w.writeheader()
        for fila in filas:
            w.writerow({k: fila.get(k, "") for k in CAMPOS_LOG})


def leer_log(log_path):
    if not log_path.exists():
        return []
    with open(log_path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def cargar_procesados(log_path):
    """Eventos ya en el log (para reejecución idempotente).
    La clave es (tipo, archivo): un positivo y un negativo nunca comparten
    evento_id, pero así el conjunto es inequívoco."""
    return {(row.get("tipo") or "positivo", row["evento"]) for row in leer_log(log_path)}


def anexar_log(log_path, fila, escribir_cabecera):
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CAMPOS_LOG, extrasaction="ignore")
        if escribir_cabecera:
            w.writeheader()
        w.writerow(fila)


def escribir_split_csv(path, asignacion):
    """asignacion: {archivo: (evento_id, zona, tipo, conjunto)}"""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["evento_id", "zona", "conjunto", "archivo", "tipo"])
        for archivo, (eid, zona, tipo, conjunto) in sorted(asignacion.items()):
            w.writerow([eid, zona, conjunto, archivo, tipo])


def leer_split_csv(path):
    """Devuelve ({archivo: (eid, zona, tipo, conjunto)}, {zona: conjunto}) o
    (None, None) si el CSV es del formato viejo (sin zona)."""
    with open(path, newline="", encoding="utf-8") as f:
        lector = csv.DictReader(f)
        if not lector.fieldnames or "zona" not in lector.fieldnames:
            return None, None
        asignacion, zonas = {}, {}
        for row in lector:
            archivo = row.get("archivo") or ""
            eid = row.get("evento_id") or ""
            zona = row.get("zona") or ""
            tipo = row.get("tipo") or "positivo"
            conjunto = row["conjunto"]
            asignacion[archivo] = (eid, zona, tipo, conjunto)
            zonas[zona] = conjunto
    return asignacion, zonas


def escribir_excluidos_csv(path, excluidos):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["archivo", "evento_id", "tipo", "razon"])
        for fila in excluidos:
            w.writerow(fila)


# ----------------------------------------------------------------------------
# Reporte
# ----------------------------------------------------------------------------

def generar_reporte(log_path, reporte_path, cfg, extra):
    """Lee el tiling_log.csv completo y agrega cifras globales y por conjunto.
    Escribe tiling_reporte.csv y devuelve el texto imprimible.

    Reporta tres niveles de balance:
    - TESELA quemada/vacía : guía FRAC_VACIAS_CONSERVAR.
    - TESELA pos/negativa  : guía PROP_NEGATIVOS_OBJETIVO (eventos quemados vs
                             eventos sin quemadura).
    - PÍXEL                : % de píxeles quemados sobre el total guardado -> guía
                             la función de pérdida (Dice/Focal vs BCE). Se da con
                             y sin negativos: al añadirlos el desbalance empeora,
                             y es el número honesto para justificar la pérdida.

    `extra` trae lo que no vive en el log: zonas por conjunto, eventos excluidos
    y negativos descartados por submuestreo."""
    if not log_path.exists():
        return "No hay log para reportar."

    filas = leer_log(log_path)

    def num(row, k):
        try:
            return float(row.get(k, 0) or 0)
        except (TypeError, ValueError):
            return 0.0

    def nuevo_agg():
        return {"eventos": 0, "eventos_pos": 0, "eventos_neg": 0, "guardadas": 0,
                "tes_pos": 0, "tes_neg": 0, "quemadas": 0, "vacias_tot": 0,
                "vacias_cons": 0, "vacias_de_pos": 0, "vacias_de_neg": 0,
                "nodata": 0, "nan_desc": 0, "nan_desc_neg": 0, "nan_imp": 0,
                "eventos_neg_sin_teselas": 0,
                "px_quem": 0, "px_tot": 0, "px_quem_pos": 0, "px_tot_pos": 0}

    agg = {c: nuevo_agg() for c in CONJUNTOS}
    global_agg = nuevo_agg()
    global_agg.update({"eventos_sin_positivas": 0, "eventos_error": 0})

    for row in filas:
        c = row.get("conjunto", "")
        estado = row.get("estado", "")
        tipo = row.get("tipo") or "positivo"
        if estado.startswith("error"):
            global_agg["eventos_error"] += 1
        guardadas = num(row, "teselas_guardadas")
        quemadas = num(row, "teselas_quemadas")
        if tipo == "positivo" and guardadas > 0 and quemadas == 0:
            global_agg["eventos_sin_positivas"] += 1
        destino = agg[c] if c in agg else None
        for dic in (destino, global_agg):
            if dic is None:
                continue
            dic["eventos"] += 1
            dic["eventos_pos" if tipo == "positivo" else "eventos_neg"] += 1
            dic["guardadas"] += guardadas
            dic["tes_pos" if tipo == "positivo" else "tes_neg"] += guardadas
            dic["quemadas"] += quemadas
            dic["vacias_tot"] += num(row, "teselas_vacias_totales")
            dic["vacias_cons"] += num(row, "teselas_vacias_conservadas")
            # de dónde sale cada tesela SIN quemadura: de un evento quemado
            # (tesela de borde/interior sin cicatriz) o de un evento negativo.
            clave_vacias = "vacias_de_pos" if tipo == "positivo" else "vacias_de_neg"
            dic[clave_vacias] += num(row, "teselas_vacias_conservadas")
            dic["nodata"] += num(row, "teselas_nodata")
            dic["nan_desc"] += num(row, "teselas_nan_descartadas")
            dic["nan_imp"] += num(row, "teselas_nan_imputadas")
            if tipo == "negativo":
                dic["nan_desc_neg"] += num(row, "teselas_nan_descartadas")
                if guardadas == 0:
                    dic["eventos_neg_sin_teselas"] += 1
            dic["px_quem"] += num(row, "px_quemados")
            dic["px_tot"] += num(row, "px_totales")
            if tipo == "positivo":
                dic["px_quem_pos"] += num(row, "px_quemados")
                dic["px_tot_pos"] += num(row, "px_totales")

    def pct(a, b):
        return (100.0 * a / b) if b else 0.0

    zonas_por_conjunto = extra.get("zonas_por_conjunto", {})
    objetivo_neg = cfg["PROP_NEGATIVOS_OBJETIVO"]

    # ---- escribir CSV de reporte ----
    with open(reporte_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["conjunto", "modo_zona", "zonas", "eventos",
                    "eventos_positivos", "eventos_negativos",
                    "teselas_guardadas", "teselas_positivas", "teselas_negativas",
                    "prop_negativos_objetivo", "prop_negativos_alcanzada",
                    "teselas_quemadas", "pct_teselas_quemadas",
                    "teselas_sin_quemadura", "pct_teselas_sin_quemadura",
                    "sin_quem_de_eventos_quemados", "sin_quem_de_eventos_negativos",
                    "teselas_conservadas_vacias", "vacias_totales_disponibles",
                    "px_quemados", "px_totales", "pct_px_quemados",
                    "pct_px_quemados_sin_negativos",
                    "eventos_excluidos_sin_zona", "negativos_descartados"])
        for c in CONJUNTOS + ("GLOBAL",):
            d = global_agg if c == "GLOBAL" else agg[c]
            es_global = c == "GLOBAL"
            n_zonas = (sum(len(v) for v in zonas_por_conjunto.values()) if es_global
                       else len(zonas_por_conjunto.get(c, ())))
            w.writerow([
                c, cfg["MODO_ZONA"], n_zonas, int(d["eventos"]),
                int(d["eventos_pos"]), int(d["eventos_neg"]),
                int(d["guardadas"]), int(d["tes_pos"]), int(d["tes_neg"]),
                objetivo_neg, round(d["tes_neg"] / d["guardadas"], 4) if d["guardadas"] else 0.0,
                int(d["quemadas"]), round(pct(d["quemadas"], d["guardadas"]), 2),
                int(d["vacias_cons"]), round(pct(d["vacias_cons"], d["guardadas"]), 2),
                int(d["vacias_de_pos"]), int(d["vacias_de_neg"]),
                int(d["vacias_cons"]), int(d["vacias_tot"]),
                int(d["px_quem"]), int(d["px_tot"]),
                round(pct(d["px_quem"], d["px_tot"]), 4),
                round(pct(d["px_quem_pos"], d["px_tot_pos"]), 4),
                extra.get("n_excluidos", 0) if es_global else "",
                extra.get("negativos_descartados", 0) if es_global else "",
            ])

    # ---- texto imprimible ----
    L = []
    g = global_agg
    L.append("=" * 68)
    L.append("REPORTE FINAL DEL TESELADO")
    L.append("=" * 68)
    L.append(f"Modo de zona            : {cfg['MODO_ZONA']}"
             + (f" (celda {cfg['TAM_CELDA']}°)" if cfg["MODO_ZONA"] == "rejilla" else ""))
    L.append(f"Zonas usadas            : "
             + "  ".join(f"{c}={len(zonas_por_conjunto.get(c, ()))}" for c in CONJUNTOS)
             + f"  (total {sum(len(v) for v in zonas_por_conjunto.values())})")
    L.append(f"Eventos procesados      : {int(g['eventos'])}"
             f"  (quemados: {int(g['eventos_pos'])}, negativos: {int(g['eventos_neg'])}, "
             f"errores: {int(g['eventos_error'])})")
    L.append(f"Eventos excluidos       : {extra.get('n_excluidos', 0)}"
             f"  (sin coordenadas/zona en {Path(cfg['CSV_EVENTOS']).name})")
    L.append(f"Teselas guardadas       : {int(g['guardadas'])}")
    L.append(f"Teselas NoData descartadas: {int(g['nodata'])}")
    L.append(f"Teselas NaN descartadas : {int(g['nan_desc'])}"
             f"  (imputadas y conservadas: {int(g['nan_imp'])}, "
             f"MAX_FRAC_NAN={cfg['MAX_FRAC_NAN']})")
    L.append("")
    L.append("Balance POSITIVOS vs NEGATIVOS (guía PROP_NEGATIVOS_OBJETIVO):")
    alcanzada = (g["tes_neg"] / g["guardadas"]) if g["guardadas"] else 0.0
    L.append(f"  Teselas de eventos quemados : {int(g['tes_pos'])}")
    L.append(f"  Teselas negativas           : {int(g['tes_neg'])}"
             f"  (descartadas por submuestreo: {extra.get('negativos_descartados', 0)} eventos)")
    L.append(f"  Proporción negativos        : {alcanzada:.3f}  (objetivo {objetivo_neg})")
    if g["guardadas"] and alcanzada < objetivo_neg - 0.01:
        L.append(f"  ! No se alcanzó el objetivo: quedó en {alcanzada:.3f}.")
        L.append(f"    Teselas de negativos descartadas por NaN: {int(g['nan_desc_neg'])}; "
                 f"{int(g['eventos_neg_sin_teselas'])} de {int(g['eventos_neg'])} eventos "
                 f"negativos no aportaron ninguna tesela.")
        L.append("    Los negativos salen de eventos con 0 ha, que suelen ser justo los de "
                 "peor cobertura HLS (por eso dieron 0 ha): sube MAX_FRAC_NAN, amplía "
                 "DIAS_POST en el export o exporta más negativos.")
    L.append(f"  NEGATIVOS_EN_TEST={cfg['NEGATIVOS_EN_TEST']}"
             + ("" if cfg["NEGATIVOS_EN_TEST"] else
                f" -> test sin negativos ({extra.get('negativos_fuera_test', 0)} "
                f"evento(s) negativo(s) de zonas de test, sin usar)"))
    L.append("")
    L.append("Balance a nivel TESELA (CON vs SIN quemadura):")
    L.append(f"  CON quemadura        : {int(g['quemadas'])}"
             f"  ({pct(g['quemadas'], g['guardadas']):.1f}% de guardadas)"
             f"   [frac. quemada >= {cfg['UMBRAL_QUEMADO']}]")
    L.append(f"  SIN quemadura        : {int(g['vacias_cons'])}"
             f"  ({pct(g['vacias_cons'], g['guardadas']):.1f}% de guardadas), de las cuales:")
    L.append(f"     - de imágenes de eventos QUEMADOS : {int(g['vacias_de_pos'])}"
             f"  ({pct(g['vacias_de_pos'], g['guardadas']):.1f}% del total)")
    L.append(f"     - de imágenes SIN quemadura       : {int(g['vacias_de_neg'])}"
             f"  ({pct(g['vacias_de_neg'], g['guardadas']):.1f}% del total)")
    L.append(f"  Vacías disponibles   : {int(g['vacias_tot'])}"
             f"  (conservadas {int(g['vacias_cons'])} con FRAC={cfg['FRAC_VACIAS_CONSERVAR']})")
    L.append(f"  Eventos sin ninguna tesela positiva: {int(g['eventos_sin_positivas'])}")
    L.append("")
    L.append("Balance a nivel PÍXEL (guía la función de pérdida):")
    L.append(f"  Con negativos        : {pct(g['px_quem'], g['px_tot']):.3f}% de píxeles quemados")
    L.append(f"  Solo eventos quemados: {pct(g['px_quem_pos'], g['px_tot_pos']):.3f}%")
    L.append("")
    L.append("Por conjunto (con_q = teselas con quemadura; sin_q = sin quemadura,")
    L.append("desglosadas según vengan de una imagen de evento quemado o sin quemadura):")
    L.append(f"  {'set':<6}{'zonas':>6}{'evts':>6}{'tesel':>7}{'con_q':>7}{'%con':>7}"
             f"{'sin_q':>7}{'%sin':>7}{'sin<-ev+':>9}{'sin<-ev-':>9}{'%px_quem':>10}")
    for c in CONJUNTOS + ("GLOBAL",):
        d = global_agg if c == "GLOBAL" else agg[c]
        n_zonas = (sum(len(v) for v in zonas_por_conjunto.values()) if c == "GLOBAL"
                   else len(zonas_por_conjunto.get(c, ())))
        L.append(f"  {c:<6}{n_zonas:>6}{int(d['eventos']):>6}"
                 f"{int(d['guardadas']):>7}{int(d['quemadas']):>7}"
                 f"{pct(d['quemadas'], d['guardadas']):>6.1f}%"
                 f"{int(d['vacias_cons']):>7}"
                 f"{pct(d['vacias_cons'], d['guardadas']):>6.1f}%"
                 f"{int(d['vacias_de_pos']):>9}{int(d['vacias_de_neg']):>9}"
                 f"{pct(d['px_quem'], d['px_tot']):>9.3f}%")
    L.append("")

    # ---- recomendación sobre FRAC_VACIAS_CONSERVAR ----
    pct_quem_tes = pct(g["quemadas"], g["guardadas"])
    L.append("Sugerencia:")
    if g["guardadas"] == 0:
        L.append("  Sin teselas guardadas; revisa UMBRAL_QUEMADO y las entradas.")
    elif pct_quem_tes < 40:
        L.append(f"  Teselas quemadas en {pct_quem_tes:.0f}% (<40%): el dataset se")
        L.append("  inclina a vacías. Considera BAJAR FRAC_VACIAS_CONSERVAR o")
        L.append("  PROP_NEGATIVOS_OBJETIVO.")
    elif pct_quem_tes > 70:
        L.append(f"  Teselas quemadas en {pct_quem_tes:.0f}% (>70%): pocos negativos.")
        if cfg["FRAC_VACIAS_CONSERVAR"] >= 1.0 and alcanzada < objetivo_neg - 0.01:
            # ya se conservan todas las vacías y aun así falta: el cuello de
            # botella no es el sorteo, es que entran pocas teselas negativas.
            L.append("  FRAC_VACIAS_CONSERVAR ya está al máximo y el objetivo de")
            L.append("  negativos no se alcanzó: el cuello de botella es la entrada.")
            L.append(f"  Sube MAX_FRAC_NAN (ahora {cfg['MAX_FRAC_NAN']}) o exporta más")
            L.append("  imágenes sin quemadura desde GEE.")
        else:
            L.append("  Considera SUBIR FRAC_VACIAS_CONSERVAR o PROP_NEGATIVOS_OBJETIVO.")
    else:
        L.append(f"  Balance de teselas en {pct_quem_tes:.0f}% quemadas (rango sano 40-70%).")
        L.append(f"  FRAC_VACIAS_CONSERVAR={cfg['FRAC_VACIAS_CONSERVAR']} parece adecuado.")
    L.append(f"  El {pct(g['px_quem'], g['px_tot']):.2f}% de píxeles quemados confirma desbalance")
    L.append("  fuerte a nivel de píxel: usa Dice o Focal loss, no BCE pura.")
    L.append("=" * 68)
    return "\n".join(L)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def preparar_split(eventos_pos, eventos_neg, cfg, split_csv):
    """Construye (o reutiliza) el split por zona sobre positivos + negativos.

    Devuelve (asignacion, zonas_por_conjunto, excluidos) donde
    asignacion = {archivo: (eid, zona, tipo, conjunto)}."""
    zonas_por_id = cargar_tabla_eventos(cfg)
    print(f"Eventos con zona en el CSV: {len(zonas_por_id)} (modo {cfg['MODO_ZONA']})")

    mapa_pos, excl_pos = mapear_zonas(eventos_pos, zonas_por_id)
    mapa_neg, excl_neg = mapear_zonas(eventos_neg, zonas_por_id)
    excluidos = ([(a, e, "positivo", r) for a, e, r in excl_pos]
                 + [(a, e, "negativo", r) for a, e, r in excl_neg])

    # tipo por archivo (un mismo nombre puede existir en las dos carpetas; se
    # tratan como eventos distintos porque vienen de fuentes distintas)
    zona_por_archivo = {}
    for archivo, (eid, zona) in mapa_pos.items():
        zona_por_archivo[("positivo", archivo)] = (eid, zona)
    for archivo, (eid, zona) in mapa_neg.items():
        zona_por_archivo[("negativo", archivo)] = (eid, zona)

    previo, zonas_previas = ({}, {})
    if split_csv.exists():
        previo, zonas_previas = leer_split_csv(split_csv)
        if previo is None:
            print(f"  ! {split_csv.name} tiene el formato viejo (sin zona); se regenera.")
            previo, zonas_previas = {}, {}
        else:
            print(f"Split reutilizado de {split_csv.name} "
                  f"({len(zonas_previas)} zona(s) ya asignada(s))")

    # zonas nuevas: las que no estaban en el split previo. Se reparten teniendo
    # en cuenta cuántos eventos tiene ya cada conjunto, para no desbalancear.
    nuevas = {k: v for k, v in zona_por_archivo.items() if v[1] not in zonas_previas}
    if nuevas:
        ocupacion = {c: 0 for c in CONJUNTOS}
        for _, (_, zona) in zona_por_archivo.items():
            c = zonas_previas.get(zona)
            if c in ocupacion:
                ocupacion[c] += 1
        # al ampliar un split existente NO se fuerza cobertura: los conjuntos ya
        # tienen zonas de la corrida anterior y moverlas rompería la trazabilidad.
        asign_zonas = split_por_zona(nuevas, cfg, ocupacion_previa=ocupacion,
                                     garantizar_cobertura=not zonas_previas)
        zonas_previas.update(asign_zonas)
        if previo:
            print(f"  + {len(asign_zonas)} zona(s) nueva(s) añadida(s) al split")

    asignacion = {}
    for (tipo, archivo), (eid, zona) in zona_por_archivo.items():
        asignacion[(tipo, archivo)] = (eid, zona, tipo, zonas_previas[zona])

    # el CSV se escribe con clave archivo (positivos y negativos no comparten id)
    escribir_split_csv(split_csv, {a: v for (t, a), v in asignacion.items()})

    zonas_por_conjunto = {c: set() for c in CONJUNTOS}
    for zona, c in zonas_previas.items():
        if c in zonas_por_conjunto:
            zonas_por_conjunto[c].add(zona)

    return asignacion, zonas_por_conjunto, excluidos


def aplicar_argumentos(cfg):
    """Overrides opcionales por línea de comandos; sin argumentos se usa CONFIG tal cual.

    --solo-test es para un conjunto de PRUEBA EXTERNO (p. ej. el Valle, transferencia
    desde Vichada): todos los eventos van a test, sin train ni val y sin negativos
    (igual que el test de Vichada, NEGATIVOS_EN_TEST=False)."""
    import argparse
    ap = argparse.ArgumentParser(description="Teselado del dataset (ver docstring del módulo)")
    ap.add_argument("--tanda", default=None,
                    help="carpeta con images/ y masks/; la salida va a <tanda>/dataset_teselado")
    ap.add_argument("--csv-eventos", default=None, help="eventos.csv de la región")
    ap.add_argument("--solo-test", action="store_true",
                    help="todo a test (conjunto de prueba externo), sin negativos")
    args = ap.parse_args()
    if args.tanda:
        t = Path(args.tanda)
        cfg.update(CARPETA_IMAGES=t / "images", CARPETA_MASKS=t / "masks",
                   CARPETA_IMAGES_NEG=t / "images_no_HA", CARPETA_MASKS_NEG=t / "masks_no_HA",
                   CARPETA_SALIDA=t / "dataset_teselado")
    if args.csv_eventos:
        cfg["CSV_EVENTOS"] = Path(args.csv_eventos)
    if args.solo_test:
        cfg.update(PROP_TRAIN=0.0, PROP_VAL=0.0, PROP_TEST=1.0, USAR_NEGATIVOS=False)
    return cfg


def main():
    cfg = aplicar_argumentos(dict(CONFIG))
    dir_img_in = Path(cfg["CARPETA_IMAGES"])
    dir_msk_in = Path(cfg["CARPETA_MASKS"])
    dir_img_neg = Path(cfg["CARPETA_IMAGES_NEG"])
    dir_msk_neg = Path(cfg["CARPETA_MASKS_NEG"])
    dir_out = Path(cfg["CARPETA_SALIDA"])
    dir_out.mkdir(parents=True, exist_ok=True)

    split_csv = dir_out / "split_eventos.csv"
    log_csv = dir_out / "tiling_log.csv"
    excluidos_csv = dir_out / "eventos_excluidos.csv"

    if not dir_img_in.exists() or not dir_msk_in.exists():
        sys.exit(f"No existen las carpetas de entrada: {dir_img_in} / {dir_msk_in}")

    eventos_pos = emparejar_eventos(dir_img_in, dir_msk_in)
    if not eventos_pos:
        sys.exit("No hay eventos emparejados entre images/ y masks/.")
    eventos_neg = []
    if cfg["USAR_NEGATIVOS"]:
        eventos_neg = emparejar_eventos(dir_img_neg, dir_msk_neg, etiqueta="negativa(s)")
        if not eventos_neg:
            print(f"  ! Sin negativos emparejados en {dir_img_neg.name}/{dir_msk_neg.name}")
    print(f"Eventos emparejados: {len(eventos_pos)} quemados, {len(eventos_neg)} negativos")

    asignacion, zonas_por_conjunto, excluidos = preparar_split(
        eventos_pos, eventos_neg, cfg, split_csv)
    escribir_excluidos_csv(excluidos_csv, excluidos)
    if excluidos:
        print(f"  ! {len(excluidos)} evento(s) excluido(s) por no tener zona "
              f"-> {excluidos_csv.name}")
    n = {c: sum(1 for v in asignacion.values() if v[3] == c) for c in CONJUNTOS}
    print("Split por zona -> " + "  ".join(
        f"{c}: {len(zonas_por_conjunto[c])} zona(s)/{n[c]} evento(s)" for c in CONJUNTOS))

    asegurar_cabecera_log(log_csv)
    procesados = cargar_procesados(log_csv)
    if procesados:
        print(f"Reejecución: {len(procesados)} evento(s) ya procesado(s), se saltan.")

    dirs = {"img_in": dir_img_in, "msk_in": dir_msk_in,
            "img_in_neg": dir_img_neg, "msk_in_neg": dir_msk_neg, "out": dir_out}
    rng = random.Random(cfg["SEMILLA"])

    escribir_cabecera = not log_csv.exists() or os.path.getsize(log_csv) == 0
    total = {c: 0 for c in CONJUNTOS}

    def correr(nombre, eid, zona, conjunto, tipo):
        """Tesela un evento, lo anexa al log y acumula. Devuelve la fila."""
        nonlocal escribir_cabecera
        try:
            fila = procesar_evento(nombre, eid, zona, conjunto, tipo, cfg, dirs, rng)
        except Exception as e:
            fila = fila_vacia(nombre, eid, tipo, zona, conjunto, f"error:{e}")
            print(f"  ! error en {nombre} ({tipo}): {e}")
        anexar_log(log_csv, fila, escribir_cabecera)
        escribir_cabecera = False
        total[conjunto] += fila["teselas_guardadas"]
        return fila

    # ---------------- 1) eventos QUEMADOS ----------------
    pendientes_pos = [e for e in eventos_pos if ("positivo", e) in asignacion]
    print(f"\nTeselando {len(pendientes_pos)} evento(s) quemado(s)...")
    for i, nombre in enumerate(pendientes_pos, 1):
        if ("positivo", nombre) in procesados:
            continue
        eid, zona, _, conjunto = asignacion[("positivo", nombre)]
        fila = correr(nombre, eid, zona, conjunto, "positivo")
        if i % 50 == 0 or i == len(pendientes_pos):
            print(f"  [{i}/{len(pendientes_pos)}] {nombre} -> {conjunto} "
                  f"({fila['teselas_guardadas']} teselas)")

    # ---------------- 2) eventos NEGATIVOS ----------------
    # El cupo se calcula sobre el LOG COMPLETO (no solo esta corrida) para que
    # una reejecución no vuelva a contar lo ya teselado. Si se quiere una
    # proporción p de negativos: neg = p/(1-p) * positivas.
    negativos_descartados = 0
    negativos_fuera_test = 0
    if eventos_neg:
        p = cfg["PROP_NEGATIVOS_OBJETIVO"]
        assert 0.0 <= p < 1.0, "PROP_NEGATIVOS_OBJETIVO debe estar en [0, 1)"
        pos_por_conjunto = {c: 0 for c in CONJUNTOS}
        neg_por_conjunto = {c: 0 for c in CONJUNTOS}
        for row in leer_log(log_csv):
            c = row.get("conjunto", "")
            if c not in pos_por_conjunto:
                continue
            try:
                g = int(float(row.get("teselas_guardadas") or 0))
            except ValueError:
                g = 0
            if (row.get("tipo") or "positivo") == "negativo":
                neg_por_conjunto[c] += g
            else:
                pos_por_conjunto[c] += g

        cupo = {}
        for c in CONJUNTOS:
            if c == "test" and not cfg["NEGATIVOS_EN_TEST"]:
                cupo[c] = 0
                continue
            objetivo = (p / (1.0 - p)) * pos_por_conjunto[c] if p > 0 else 0
            cupo[c] = max(0, int(round(objetivo)) - neg_por_conjunto[c])
        print(f"\nCupo de teselas negativas (objetivo {p}): "
              + "  ".join(f"{c}={cupo[c]}" for c in CONJUNTOS))

        # orden aleatorio reproducible: cuando sobran negativos, el submuestreo
        # no puede depender del orden alfabético (sesgaría por evento_id/fecha).
        candidatos = [e for e in eventos_neg if ("negativo", e) in asignacion]
        random.Random(cfg["SEMILLA"] + 1).shuffle(candidatos)

        usadas = {c: 0 for c in CONJUNTOS}
        procesados_neg = 0
        for nombre in candidatos:
            eid, zona, _, conjunto = asignacion[("negativo", nombre)]
            if conjunto == "test" and not cfg["NEGATIVOS_EN_TEST"]:
                negativos_fuera_test += 1
                continue
            if ("negativo", nombre) in procesados:
                continue
            if usadas[conjunto] >= cupo[conjunto]:
                # sobrepasado el cupo: NO se registra en el log, así una corrida
                # futura con más positivos puede volver a considerarlo.
                negativos_descartados += 1
                continue
            fila = correr(nombre, eid, zona, conjunto, "negativo")
            usadas[conjunto] += fila["teselas_guardadas"]
            procesados_neg += 1
        print(f"Negativos teselados: {procesados_neg}  "
              f"(descartados por cupo: {negativos_descartados}"
              + (f", fuera de test: {negativos_fuera_test}" if negativos_fuera_test else "")
              + ")")

    print("\nTeselas guardadas por conjunto (esta corrida):")
    for c in CONJUNTOS:
        print(f"  {c}: {total[c]}")

    reporte_csv = dir_out / "tiling_reporte.csv"
    extra = {"zonas_por_conjunto": zonas_por_conjunto,
             "n_excluidos": len(excluidos),
             "negativos_descartados": negativos_descartados,
             "negativos_fuera_test": negativos_fuera_test}
    texto = generar_reporte(log_csv, reporte_csv, cfg, extra)
    print("\n" + texto)
    print(f"\nArchivos: {split_csv.name}  |  {log_csv.name}  |  "
          f"{reporte_csv.name}  |  {excluidos_csv.name}")


if __name__ == "__main__":
    main()
