#!/usr/bin/env python3
"""
Exportación del dataset de área quemada usando la API de Python de Earth Engine.

Lee el asset 'eventos' (subido desde eventos.csv) O un CSV local, filtra los
eventos con >= MIN_INSTANCIAS detecciones, calcula dNBR sobre HLS y lanza tareas
de exportación a Drive:

  <CARPETA_IMAGES>/evento_XXXX.tif  -> POST-incendio, todas las bandas HLS (entrada)
  <CARPETA_MASKS>/evento_XXXX.tif   -> máscara binaria quemado (etiqueta dNBR)

IMPORTANTE: Export.image.toDrive NO soporta subcarpetas anidadas en 'folder'
(algo como "base/images" no crea la ruta anidada). Por eso se usan DOS carpetas
planas separadas, una para imágenes y otra para máscaras. Los archivos pueden
compartir el nombre (evento_XXXX.tif) porque están en carpetas distintas, y así
quedan emparejados imagen<->máscara por nombre.

La ventana es deliberadamente grande (20.4 km de lado = 3x3 teselas de 224 px a
30 m). La cicatriz ocupa los mismos metros la hagas como la hagas, así que las
teselas de más son sabana SIN quemar de la misma escena, fecha y calidad: son la
fuente principal de ejemplos negativos, y salen gratis con la misma exportación.

Todo evento pasa una puerta de cobertura (MIN_COBERTURA) antes de exportarse: si
el composite tiene demasiados píxeles enmascarados, se descarta. Sin esa puerta,
un recorte sin imagen da dNBR nulo -> 0 ha, y el modo "sin_quemadura" acababa
exportando .tif vacíos.

Dos MODOS (para equilibrar el dataset positivo/negativo):
  - "quemado"       -> exporta solo eventos CON área quemada (ha > 0). Por defecto.
  - "sin_quemadura" -> exporta solo eventos SIN área quemada (ha == 0), es decir
                       los ejemplos negativos. La máscara sale toda en 0 (no se
                       aplica selfMask, si no el .tif quedaría enmascarado entero).

Ambos modos escriben en las MISMAS dos carpetas de Drive: los nombres no chocan
porque un evento o tiene hectáreas o no las tiene, nunca las dos cosas, así que
el dataset final queda mezclado (positivos + negativos) y listo para teselar.

Requisitos:
    pip install earthengine-api pandas
    earthengine authenticate      # una sola vez
    export EE_PROJECT=<tu-proyecto-de-google-cloud>   # o --proyecto

Uso:
    # Los mismos 1000 eventos del dataset de la tesis (la lista sale del log):
    python codigo/3_gee/exportar_dataset_dnbr.py \\
        --eventos-de-log resultados/logs_descarga/descarga_imagenes_1000_30m.csv \\
        --log resultados/logs_descarga/reproduccion.csv

    python codigo/3_gee/exportar_dataset_dnbr.py                     # CONFIG (>= 20 det., tope 1000)
    python codigo/3_gee/exportar_dataset_dnbr.py 150                 # override del mínimo de detecciones
    python codigo/3_gee/exportar_dataset_dnbr.py --max-eventos 300   # tope de eventos a exportar
    python codigo/3_gee/exportar_dataset_dnbr.py --modo sin_quemadura --max-eventos 300

Sin --eventos-de-log, el tope se llena en el orden en que llegan los eventos. En
la tesis se recorrió un asset de GEE en orden creciente de duración (los empates
quedan en un orden interno de GEE), así que solo el log reproduce la lista exacta.
"""

import argparse
import csv
import os
import time
from pathlib import Path

import ee
import pandas as pd

# =====================================================================
# CONFIG
# =====================================================================
RAIZ = Path(__file__).resolve().parents[2]
DATOS = RAIZ / "datos"
RESULTADOS = RAIZ / "resultados"

# Fuente de eventos: elige UNA de las dos vías.
#   - CSV local (por defecto): el CSV se filtra en local antes de subirlo, así que
#     con el umbral de detecciones de la tesis no choca con el límite de 10 MB de
#     payload de la API.
#   - Asset: sube eventos.csv a tu proyecto como asset de tabla llamado
#     ASSET_NOMBRE y pon USAR_ASSET = True. La ruta queda
#     projects/<PROYECTO_GEE>/assets/<ASSET_NOMBRE>.
USAR_ASSET = False
ASSET_NOMBRE = "eventos_vichada"
ASSET_EVENTOS = None    # se arma en main() con el proyecto
CSV_LOCAL = DATOS / "procesados/eventos/5.0_3.0_3/vichada/eventos.csv"

MIN_INSTANCIAS = 20     # mínimo de detecciones por evento (2,051 candidatos en Vichada)

# Máximo de eventos a EXPORTAR (no de eventos recorridos): los descartados por
# falta de escenas o por no cumplir el modo no gastan cupo. None = todo el archivo.
MAX_EVENTOS = 1000
# "quemado" = solo eventos con ha > 0 (positivos).
# "sin_quemadura" = solo eventos con ha == 0 (negativos, para equilibrar).
MODO = "quemado"
MODOS_VALIDOS = ("quemado", "sin_quemadura")

# Medio lado del cuadrado (centro -> borde). 10200 m => lado 20.4 km => 680 px a
# 30 m, que recortado al múltiplo de 224 del teselado da 672 px = 3x3 teselas.
# Los 8 px de sobra son margen: bounds() de un buffer métrico reproyectado a
# EPSG:4326 no cae exacto, y quedarse en 671 px costaría una fila de teselas.
# La ventana grande es deliberada: la cicatriz ocupa los mismos metros, así que
# las teselas extra son sabana sin quemar -> negativos reales, de la misma
# escena, fecha y calidad que la positiva (ver docs/decisiones-tesis.md).
BUFFER_METROS = 10200
DIAS_PRE = 40            # ventana atrás desde fecha_inicio (escena PRE)
DIAS_POST = 40           # ventana adelante desde fecha_fin (escena POST)
MAX_NUBES = 70           # % máximo de nube por escena (HLS filtra por CLOUD_COVERAGE)
UMBRAL_DNBR = 0.35       # umbral de área quemada (Key & Benson moderado)

# Resolución de exportación. HLS entrega L30 y S30 en la MISMA grilla de 30 m
# (B8A/B11/B12 de Sentinel vienen ya remuestreadas a 30 m en el producto
# armonizado), así que 30 es la resolución nativa: exportar a 20 solo duplicaba
# píxeles sin añadir información. Además es el GSD con el que se preentrenó
# Prithvi-EO-2.0, así que la entrada queda a la escala que el modelo espera.
ESCALA = 30

# Cobertura mínima de píxeles VÁLIDOS (no enmascarados por Fmask ni fuera de
# huella) exigida para exportar. Es el filtro que faltaba: sin él, un composite
# totalmente enmascarado da dNBR nulo -> 0 ha, y el modo "sin_quemadura" acababa
# exportando .tif vacíos en vez de terreno sin quemar.
#   cobertura_post -> calidad de la IMAGEN de entrada
#   cobertura_dnbr -> calidad de la ETIQUETA (necesita PRE y POST a la vez)
MIN_COBERTURA = 0.90

# Dos carpetas planas en Drive (sin subcarpetas anidadas). Deben ser distintas
# entre sí para que imagen y máscara no colisionen.
# Nombres NUEVOS a propósito: los .tif de la tanda anterior son de 20 m y 451 px,
# incompatibles con estos (30 m, ~680 px). Si se mezclan en la misma carpeta, el
# teselado los junta sin avisar y el dataset queda con dos escalas.
# Al bajarlas de Drive van a datos/procesados/imagenes_eventos/
# event_images_30m_20_4km/{images,masks}/, que es lo que lee teselar_dataset.py.
CARPETA_IMAGES = "images_events_30m"
CARPETA_MASKS = "masks_events_30m"

# Proyecto de Google Cloud asociado a tu cuenta de Earth Engine: variable de
# entorno EE_PROJECT o --proyecto.
PROYECTO_GEE = os.environ.get("EE_PROJECT")

# Log de la corrida: se va escribiendo evento a evento (se hace append entre
# corridas, la cabecera solo se escribe si el archivo aún no existe). El de la
# tesis es logs_descarga/descarga_imagenes_1000_30m.csv: no se pisa por defecto.
LOG_CSV = RESULTADOS / "logs_descarga/descarga_imagenes.csv"
LOG_COLUMNAS = ["evento_id", "procesado", "razon", "hectareas",
                "cobertura_post", "cobertura_dnbr"]

# Bandas HLS comunes, renombradas a un set homogéneo entre L30 y S30
BANDAS_COMUNES = ["coastal", "blue", "green", "red", "nir", "swir1", "swir2"]


# =====================================================================
# Funciones HLS
# =====================================================================
def mask_hls(img):
    """Enmascara nube, nube adyacente y sombra usando la banda Fmask."""
    fmask = img.select("Fmask")
    cloud = fmask.bitwiseAnd(1 << 1).neq(0)
    cloud_adj = fmask.bitwiseAnd(1 << 2).neq(0)
    cloud_shadow = fmask.bitwiseAnd(1 << 3).neq(0)
    mala = cloud.Or(cloud_adj).Or(cloud_shadow)
    return img.updateMask(mala.Not())


def preparar_l30(img):
    # HLSL30 (Landsat): B1..B7 = coastal, blue, green, red, nir, swir1, swir2
    return (mask_hls(img)
            .select(["B1", "B2", "B3", "B4", "B5", "B6", "B7"], BANDAS_COMUNES)
            .copyProperties(img, ["system:time_start"]))


def preparar_s30(img):
    # HLSS30 (Sentinel-2): B1,B2,B3,B4,B8A,B11,B12 ~ coastal,blue,green,red,nir,swir1,swir2
    return (mask_hls(img)
            .select(["B1", "B2", "B3", "B4", "B8A", "B11", "B12"], BANDAS_COMUNES)
            .copyProperties(img, ["system:time_start"]))


def coleccion_hls(area, fecha_ini, fecha_fin):
    """L30 + S30. Fusionarlas casi duplica las escenas que entran al composite,
    que es la forma más barata de quitarle huecos a la mediana. No hay penalidad
    de resolución: HLS entrega ambas en la misma grilla de 30 m (ver ESCALA)."""
    l30 = (ee.ImageCollection("NASA/HLS/HLSL30/v002")
           .filterBounds(area).filterDate(fecha_ini, fecha_fin)
           .filter(ee.Filter.lt("CLOUD_COVERAGE", MAX_NUBES)).map(preparar_l30))
    s30 = (ee.ImageCollection("NASA/HLS/HLSS30/v002")
           .filterBounds(area).filterDate(fecha_ini, fecha_fin)
           .filter(ee.Filter.lt("CLOUD_COVERAGE", MAX_NUBES)).map(preparar_s30))
    return l30.merge(s30)


def nbr(img):
    return img.normalizedDifference(["nir", "swir2"]).rename("NBR")


def procesar_evento(feat):
    """Devuelve (post, mascara, area, escenas, calidad) para un ee.Feature.

    `escenas` y `calidad` son ee.Dictionary para traerse todos los escalares en
    DOS getInfo por evento en vez de cuatro. Van separados a propósito: si una
    ventana quedó sin escenas, el composite no tiene bandas y evaluar `calidad`
    reventaría con "No band named 'nir'"; por eso primero se consulta `escenas`
    y solo si hay material se pide `calidad`.

    La máscara se devuelve CRUDA (0/1 sin selfMask); quien exporta decide si le
    aplica selfMask, porque en los negativos un selfMask dejaría el .tif vacío."""
    lat = ee.Number(feat.get("centroide_lat"))
    lon = ee.Number(feat.get("centroide_lon"))
    area = ee.Geometry.Point([lon, lat]).buffer(BUFFER_METROS).bounds()

    f_ini = ee.Date(feat.get("fecha_inicio"))
    f_fin = ee.Date(feat.get("fecha_fin"))

    col_pre = coleccion_hls(area, f_ini.advance(-DIAS_PRE, "day"), f_ini)
    col_post = coleccion_hls(area, f_fin.advance(1, "day"), f_fin.advance(DIAS_POST, "day"))

    escenas = ee.Dictionary({
        "evento_id": feat.get("evento_id"),
        "n_pre": col_pre.size(),
        "n_post": col_post.size(),
    })

    pre = col_pre.median().clip(area)
    post = col_post.median().clip(area)

    dnbr = nbr(pre).subtract(nbr(post)).rename("dNBR")
    mascara = dnbr.gte(UMBRAL_DNBR).rename("quemado")

    ha = (mascara.multiply(ee.Image.pixelArea())
          .reduceRegion(reducer=ee.Reducer.sum(), geometry=area,
                        scale=ESCALA, maxPixels=1e9)
          .getNumber("quemado").divide(10000))

    # Fracción de píxeles válidos. image.mask() devuelve 1/0 y NO está
    # enmascarada, así que su media sobre el área es la cobertura real.
    # cobertura_dnbr <= cobertura_post porque el dNBR necesita PRE y POST: mide
    # qué parte del recorte tiene etiqueta de verdad y no un "no quemado" que en
    # realidad es "no se sabe".
    cob_post = (post.select("nir").mask()
                .reduceRegion(reducer=ee.Reducer.mean(), geometry=area,
                              scale=ESCALA, maxPixels=1e9).getNumber("nir"))
    cob_dnbr = (dnbr.mask()
                .reduceRegion(reducer=ee.Reducer.mean(), geometry=area,
                              scale=ESCALA, maxPixels=1e9).getNumber("dNBR"))

    calidad = ee.Dictionary({"ha": ha, "cob_post": cob_post, "cob_dnbr": cob_dnbr})

    return post, mascara, area, escenas, calidad


# =====================================================================
# Log
# =====================================================================
def migrar_log():
    """Añade las columnas de cobertura a un log de corridas anteriores.
    El log se hace append entre corridas; sin esto, las filas nuevas quedarían
    con dos columnas más que la cabecera y el CSV dejaría de ser legible."""
    if not os.path.exists(LOG_CSV) or os.path.getsize(LOG_CSV) == 0:
        return
    with open(LOG_CSV, newline="", encoding="utf-8") as f:
        filas = list(csv.reader(f))
    if not filas or filas[0] == LOG_COLUMNAS:
        return
    faltan = len(LOG_COLUMNAS) - len(filas[0])
    if faltan <= 0:
        return
    print(f"  Migrando {LOG_CSV.name}: se añaden {faltan} columna(s) nueva(s)")
    with open(LOG_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(LOG_COLUMNAS)
        for fila in filas[1:]:
            w.writerow(fila + [""] * faltan)


def abrir_log():
    """Abre el CSV de log en modo append y escribe la cabecera si es nuevo."""
    LOG_CSV.parent.mkdir(parents=True, exist_ok=True)
    migrar_log()
    nuevo = not os.path.exists(LOG_CSV) or os.path.getsize(LOG_CSV) == 0
    f = open(LOG_CSV, "a", newline="", encoding="utf-8")
    writer = csv.writer(f)
    if nuevo:
        writer.writerow(LOG_COLUMNAS)
        f.flush()
    return f, writer


def log_evento(f, writer, evento_id, procesado, razon="", hectareas=0,
               cob_post="", cob_dnbr=""):
    """Añade un registro al log y hace flush para no perder nada si algo falla."""
    writer.writerow([evento_id, procesado, razon, hectareas, cob_post, cob_dnbr])
    f.flush()


# =====================================================================
# Cargar eventos: asset o CSV local -> FeatureCollection
# =====================================================================
def inicializar_ee(proyecto=None):
    """ee.Initialize con el proyecto de --proyecto o de EE_PROJECT. Lo reutilizan
    cobertura_eventos.py y exportar_pre_evento.py."""
    proyecto = proyecto or PROYECTO_GEE
    if not proyecto:
        raise SystemExit("Falta el proyecto de Earth Engine: define la variable de "
                         "entorno EE_PROJECT o pasa --proyecto <id>.")
    ee.Initialize(project=proyecto)
    return proyecto


def ids_exportados(log_csv):
    """evento_id con procesado == 'Si' en un log de exportación.

    Se lee con csv y se mira solo el segundo campo, porque el log de la tesis
    tiene una línea mal formada (evento_10008 termina en '0.999Si,')."""
    ids = []
    with open(log_csv, newline="", encoding="utf-8") as f:
        lector = csv.reader(f)
        next(lector)
        for fila in lector:
            if len(fila) > 1 and fila[1] == "Si":
                ids.append(int(fila[0].replace("evento_", "")))
    return ids


def cargar_eventos(solo_ids=None):
    if USAR_ASSET:
        fc = ee.FeatureCollection(ASSET_EVENTOS)
        if solo_ids is not None:
            fc = fc.filter(ee.Filter.inList("evento_id", solo_ids))
    else:
        df = pd.read_csv(CSV_LOCAL, dtype={"CODIGO_MUNICIPIO": str})
        # Filtrar en local reduce el payload de la API (el servidor repite el filtro)
        df = df[df["n_detecciones"] >= MIN_INSTANCIAS]
        if solo_ids is not None:
            df = df[df["evento_id"].isin(solo_ids)]
        feats = []
        for _, r in df.iterrows():
            geom = ee.Geometry.Point([float(r["centroide_lon"]), float(r["centroide_lat"])])
            props = {
                "evento_id": int(r["evento_id"]),
                "centroide_lat": float(r["centroide_lat"]),
                "centroide_lon": float(r["centroide_lon"]),
                "fecha_inicio": str(r["fecha_inicio"]),
                "fecha_fin": str(r["fecha_fin"]),
                "n_detecciones": int(r["n_detecciones"]),
            }
            feats.append(ee.Feature(geom, props))
        fc = ee.FeatureCollection(feats)
    # Prefiltrado en el servidor: los eventos que no llegan a MIN_INSTANCIAS ni
    # siquiera se traen al cliente (no quedan registrados en el log).
    return fc.filter(ee.Filter.gte("n_detecciones", MIN_INSTANCIAS))


def parsear_argumentos():
    """min_instancias sigue siendo posicional (compatibilidad con el uso previo)."""
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("min_instancias", nargs="?", type=int, default=MIN_INSTANCIAS,
                    help=f"mínimo de detecciones por evento (por defecto {MIN_INSTANCIAS})")
    ap.add_argument("--max-eventos", type=int, default=MAX_EVENTOS,
                    help="máximo de eventos a exportar (por defecto: todos)")
    ap.add_argument("--modo", choices=MODOS_VALIDOS, default=MODO,
                    help='"quemado" = eventos con ha > 0 (por defecto); '
                         '"sin_quemadura" = eventos con ha == 0 (negativos)')
    # Overrides para exportar OTRA región (p. ej. el Valle, prueba de transferencia)
    # sin tocar la configuración de Vichada. Los evento_id de cada departamento
    # empiezan en 0, así que otra región necesita carpetas de Drive y log PROPIOS:
    # si comparte carpeta, evento_0005 del Valle pisaría al de Vichada.
    ap.add_argument("--csv-eventos", default=None,
                    help="eventos.csv local (usa la vía CSV en vez del asset)")
    ap.add_argument("--carpeta-images", default=None,
                    help=f"carpeta de Drive para las imágenes (def: {CARPETA_IMAGES})")
    ap.add_argument("--carpeta-masks", default=None,
                    help=f"carpeta de Drive para las máscaras (def: {CARPETA_MASKS})")
    ap.add_argument("--log", default=None, help=f"CSV de log (def: {LOG_CSV})")
    ap.add_argument("--eventos-de-log", default=None,
                    help="exporta solo los eventos con procesado == 'Si' en este log "
                         "(reproduce una corrida anterior; el tope deja de aplicar)")
    ap.add_argument("--proyecto", default=None,
                    help="proyecto de Google Cloud de Earth Engine (def: $EE_PROJECT)")
    return ap.parse_args()


def main():
    global MIN_INSTANCIAS, MAX_EVENTOS, MODO, ASSET_EVENTOS
    global USAR_ASSET, CSV_LOCAL, CARPETA_IMAGES, CARPETA_MASKS, LOG_CSV
    args = parsear_argumentos()
    MIN_INSTANCIAS = args.min_instancias
    MAX_EVENTOS = args.max_eventos
    MODO = args.modo
    if args.csv_eventos:
        USAR_ASSET, CSV_LOCAL = False, Path(args.csv_eventos)
    CARPETA_IMAGES = args.carpeta_images or CARPETA_IMAGES
    CARPETA_MASKS = args.carpeta_masks or CARPETA_MASKS
    LOG_CSV = Path(args.log) if args.log else LOG_CSV
    solo_ids = None
    if args.eventos_de_log:
        solo_ids = ids_exportados(args.eventos_de_log)
        MAX_EVENTOS = None
        print(f"Eventos de {args.eventos_de_log}: {len(solo_ids)}")
    if CARPETA_IMAGES == CARPETA_MASKS:
        print("--carpeta-images y --carpeta-masks deben ser distintas.")
        return
    if MAX_EVENTOS is not None and MAX_EVENTOS <= 0:
        print("--max-eventos debe ser mayor que 0.")
        return

    proyecto = inicializar_ee(args.proyecto)
    ASSET_EVENTOS = f"projects/{proyecto}/assets/{ASSET_NOMBRE}"
    print(f"Eventos: {CSV_LOCAL if not USAR_ASSET else ASSET_EVENTOS}")
    print(f"Drive: {CARPETA_IMAGES} / {CARPETA_MASKS} | log: {LOG_CSV}")
    print(f"Mínimo de detecciones: {MIN_INSTANCIAS}")
    print(f"Modo: {MODO} " +
          ("(solo eventos CON área quemada)" if MODO == "quemado"
           else "(solo eventos SIN área quemada, para equilibrar el dataset)"))
    print(f"Máximo de eventos a exportar: "
          f"{MAX_EVENTOS if MAX_EVENTOS is not None else 'todos'}")

    eventos = cargar_eventos(solo_ids)
    n = eventos.size().getInfo()
    print(f"Eventos que cumplen el filtro: {n}")
    if n == 0:
        print("No hay eventos que cumplan el umbral. Nada que exportar.")
        return

    lista = eventos.toList(n)
    exportados = 0
    tareas_lanzadas = 0
    descartados = 0

    log_f, log_w = abrir_log()
    print(f"Log de la corrida: {os.path.abspath(LOG_CSV)}")

    try:
        for i in range(n):
            # El tope cuenta eventos EXPORTADOS, no recorridos: un descarte no
            # consume cupo, así siempre se llega al número pedido si hay material.
            if MAX_EVENTOS is not None and exportados >= MAX_EVENTOS:
                print(f"\nTope alcanzado: {MAX_EVENTOS} eventos exportados "
                      f"(se revisaron {i} de {n}).")
                break

            feat = ee.Feature(lista.get(i))
            post, mascara, area, escenas, calidad = procesar_evento(feat)

            info = escenas.getInfo()
            eid = int(info["evento_id"])
            nombre = f"evento_{eid:04d}"
            npre, npost = info["n_pre"], info["n_post"]
            if npre == 0 or npost == 0:
                print(f"  Descartado (sin escenas HLS: pre={npre}, post={npost}): evento {eid}. "
                    f"Prueba a ampliar DIAS_PRE/DIAS_POST o subir MAX_NUBES.")
                log_evento(log_f, log_w, nombre, "No", "Sin imagenes")
                descartados += 1
                continue

            # Segundo (y último) viaje al servidor: hectáreas + cobertura.
            q = calidad.getInfo()
            ha_val = q["ha"] or 0.0
            cob_post = q["cob_post"] or 0.0
            cob_dnbr = q["cob_dnbr"] or 0.0

            # La puerta de cobertura va ANTES del criterio de hectáreas: sin ella,
            # un composite enmascarado da 0 ha y se colaba como "sin quemadura".
            if cob_post < MIN_COBERTURA or cob_dnbr < MIN_COBERTURA:
                print(f"  Descartado (cobertura post={cob_post:.2f} dnbr={cob_dnbr:.2f} "
                      f"< {MIN_COBERTURA}): evento {eid}")
                log_evento(log_f, log_w, nombre, "No", "Cobertura insuficiente",
                           f"{ha_val:.2f}", f"{cob_post:.3f}", f"{cob_dnbr:.3f}")
                descartados += 1
                continue

            if MODO == "quemado" and ha_val <= 0:
                print(f"  Descartado (0 ha, se pidió modo quemado): evento {eid}")
                log_evento(log_f, log_w, nombre, "No", "Sin hectareas", 0,
                           f"{cob_post:.3f}", f"{cob_dnbr:.3f}")
                descartados += 1
                continue
            if MODO == "sin_quemadura" and ha_val > 0:
                print(f"  Descartado ({ha_val:.2f} ha, se pidió modo sin_quemadura): evento {eid}")
                log_evento(log_f, log_w, nombre, "No", "Con hectareas",
                           f"{ha_val:.2f}", f"{cob_post:.3f}", f"{cob_dnbr:.3f}")
                descartados += 1
                continue

            # En los negativos la máscara va CRUDA (todo ceros). Con selfMask el
            # .tif saldría enmascarado entero y el teselado no vería la etiqueta 0.
            mascara_export = mascara.selfMask() if MODO == "quemado" else mascara

            # OJO: 'description' debe ser único por tarea (identifica la tarea en GEE);
            # 'fileNamePrefix' es el nombre del archivo. Imagen y máscara comparten
            # fileNamePrefix pero van a CARPETAS distintas, así quedan emparejados.
            tarea_img = ee.batch.Export.image.toDrive(
                image=post.toFloat(),
                description=f"img_{nombre}",
                folder=CARPETA_IMAGES,
                fileNamePrefix=nombre,
                region=area, scale=ESCALA, crs="EPSG:4326", maxPixels=int(1e9))
            tarea_mask = ee.batch.Export.image.toDrive(
                image=mascara_export.toByte(),
                description=f"mask_{nombre}",
                folder=CARPETA_MASKS,
                fileNamePrefix=nombre,
                region=area, scale=ESCALA, crs="EPSG:4326", maxPixels=int(1e9))

            tarea_img.start()
            tarea_mask.start()
            exportados += 1
            tareas_lanzadas += 2
            log_evento(log_f, log_w, nombre, "Si", "", f"{ha_val:.2f}",
                       f"{cob_post:.3f}", f"{cob_dnbr:.3f}")
            print(f"  Lanzado: {nombre} ({ha_val:.2f} ha, cob {cob_post:.2f}) -> img+mask "
                  f"[{exportados}"
                  f"{'/' + str(MAX_EVENTOS) if MAX_EVENTOS is not None else ''}]")
    finally:
        log_f.close()

    print(f"\nResumen ({MODO}): {exportados} eventos exportados "
          f"({tareas_lanzadas} tareas), {descartados} eventos descartados.")
    print(f"  Imágenes -> carpeta Drive: {CARPETA_IMAGES}")
    print(f"  Máscaras -> carpeta Drive: {CARPETA_MASKS}")
    print("Sigue el progreso en https://code.earthengine.google.com/tasks "
          "o con: earthengine task list")


if __name__ == "__main__":
    main()