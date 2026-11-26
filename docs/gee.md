# Google Earth Engine — especificidades del proyecto

## Datasets HLS

- `NASA/HLS/HLSL30/v002` — L30, Landsat 8/9, ~30 m. Bandas relevantes:
  `B1..B7` = coastal, blue, green, red, nir(B5), swir1(B6), swir2(B7).
- `NASA/HLS/HLSS30/v002` — S30, Sentinel-2 A/B, ~30 m. Bandas:
  `B1,B2,B3,B4,B8A,B11,B12` = coastal, blue, green, red, nir(B8A), swir1(B11),
  swir2(B12). OJO: en S30, B5/B6/B7 son red-edge, NO swir.
- Ambas se renombran al set común `coastal,blue,green,red,nir,swir1,swir2` antes
  de mergear, para que L30 y S30 sean intercambiables.
- Filtro de nube por propiedad `CLOUD_COVERAGE`. Usar `MAX_NUBES=70`.
- Cobertura temporal: L30 desde 2013-04-11, S30 desde 2015-11-28.

## Máscara de nubes (Fmask)

Banda `Fmask`. Bits: 1=cloud, 2=adjacent cloud, 3=cloud shadow. Se descartan:
```
cloud = fmask.bitwiseAnd(1<<1).neq(0)
cloudAdj = fmask.bitwiseAnd(1<<2).neq(0)
cloudShadow = fmask.bitwiseAnd(1<<3).neq(0)
img.updateMask(cloud.Or(cloudAdj).Or(cloudShadow).Not())   # .or_/.not_ en JS: .or().not()
```

## NBR / dNBR

```
NBR = (nir - swir2) / (nir + swir2)          # normalizedDifference(['nir','swir2'])
dNBR = NBR_pre - NBR_post                     # positivo = pérdida de vegetación
mascara = dNBR.gte(UMBRAL_DNBR)               # área quemada
```
Composite por `median()` de la ventana (rellena huecos de nube entre escenas).
Si una ventana queda vacía tras filtros, `median()` da imagen SIN bandas y
`normalizedDifference` falla con `No band named 'nir'`. Por eso se cuentan las
escenas (`col.size()`) y se salta el evento si pre o post = 0.

## Error de payload (>10 MB)

Construir una FeatureCollection con ~2000 features en el código (modo CSV local)
supera el límite de payload por request. Solución: subir `eventos.csv` como
ASSET y usar `USAR_ASSET=True`. El asset vive en GEE, no se envía por red.

## Inicialización

`ee.Initialize()` solo ya NO funciona: exige project. Usar
`ee.Initialize(project=PROYECTO_GEE)`. El project id se ve en
code.earthengine.google.com o con `earthengine set_project`. Autenticar una vez
con `earthengine authenticate`.

## Export a Drive

- `folder` NO soporta subcarpetas anidadas (`"base/images"` no crea la ruta).
  Usar dos carpetas PLANAS distintas (`CARPETA_IMAGES`, `CARPETA_MASKS`).
- `description` (nombre de la tarea) debe ser único por tarea → `img_`/`mask_`.
- `fileNamePrefix` (nombre del archivo) puede coincidir entre carpetas →
  `evento_XXXX` en ambas, así quedan emparejadas.
- Export corre en servidores GEE y deja los archivos en Drive (no en disco
  local). Bajar con app de Drive o rclone. Alternativa que sí respeta rutas con
  `/`: exportar a bucket de Google Cloud Storage.
- Lanzamiento masivo: API Python con `tarea.start()` en bucle (evita dar Run
  manual a miles de tareas en la pestaña Tasks).

## Costos / cuotas (uso académico)

Uso académico/investigación no comercial = gratuito, sin tarjeta ni facturación
por defecto (no hay cobro sorpresa). Desde 2026-04-27 hay cuota mensual de
EECU-horas por proyecto que se reinicia cada mes: al exceder, la cuenta entra en
modo restringido (más lento), NO genera cobro. Tiers: Community (150 EECU-h) →
Contributor (1000 EECU-h), ambos gratis. Recomendación: correr una prueba
pequeña (MIN_INSTANCIAS alto) para estimar consumo antes de lanzar los ~2000
eventos; si excede, subir a Contributor (gratis) o partir en dos meses.

## Geometría cuadrada

`ee.Geometry.Point([lon,lat]).buffer(BUFFER_METROS).bounds()` da un cuadrado de
lado 2*BUFFER_METROS centrado en el punto. Preferible a Rectangle manual (evita
convertir metros a grados, que depende de la latitud).
