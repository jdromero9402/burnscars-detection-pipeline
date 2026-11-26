# Scripts del pipeline — entradas, salidas y convenciones

Todos en Python. Los locales tienen un bloque CONFIG arriba y se corren sin argumentos; varios aceptan
overrides por línea de comandos. Todos fuerzan `CODIGO_MUNICIPIO` a texto.

## Rutas: ancladas a la raíz del proyecto

Cada script calcula la raíz con `Path(__file__).resolve().parents[2]` y arma sus
rutas desde ahí (`DATOS = RAIZ / "datos"`, `RESULTADOS = RAIZ / "resultados"`).
Se corren **desde cualquier carpeta**:

    python codigo/2_firms/4_agrupar_eventos.py

## Convención de nombres de salida: la carpeta indica la etapa

El archivo conserva su nombre (`modis.csv` / `viirs.csv`) y lo que cambia es la
carpeta. Ya no se apilan prefijos:

    datos/crudos/firms/<depto>/modis.csv
    datos/intermedios/firms/<depto>/con_municipio/modis.csv
    datos/intermedios/firms/<depto>/depurado/modis.csv
    datos/intermedios/firms/<depto>/dentro_depto/modis.csv
    datos/intermedios/firms/<depto>/fuera_depto/modis.csv

## Dónde vive cada cosa

| Carpeta | Qué contiene |
|---|---|
| `datos/crudos/` | Descargas sin tocar: FIRMS, consolidados IDEAM/UNGRD, DIVIPOLA, shapefile |
| `datos/intermedios/` | FIRMS a medio procesar (por etapa) |
| `datos/procesados/` | Oficiales limpios, eventos del clustering, imágenes y teselas |
| `resultados/` | Gráficas, concordancia, barrido, logs de descarga, análisis de nulos |

---

## `codigo/1_fuentes_oficiales/limpiar_ideam.py` y `limpiar_ungrd.py`

Limpian los consolidados oficiales. Reciben `(entrada, salida)`; IDEAM además
recibe el CSV DIVIPOLA como argumento intermedio para asignar `CODIGO_MUNICIPIO`
por cruce de nombre depto+municipio (UNGRD ya trae el código).

- Salida: `FECHA` (ISO YYYY-MM-DD), `DEPARTAMENTO`, `MUNICIPIO`,
  `CODIGO_MUNICIPIO`, `HECTAREAS`. Texto en minúsculas, UTF-8.
- Lee con `utf-8-sig` (BOM de Excel). Autodetecta separador `,`/`;`.
- IDEAM: el MES puede venir como texto (`OCTUBRE`), número o abreviatura; hay un
  `parse_mes` que cubre los tres, y respaldo desde la columna `DIA` (fecha
  completa). El año se detecta exacto (`anio`/`ao`), no por prefijo "a".
- IDEAM avisa qué municipios no cruzaron con DIVIPOLA (nombres oficiales tipo
  "Guadalajara de Buga" vs "Buga").

## `codigo/2_firms/1_asignar_municipio.py`

Spatial join de hotspots FIRMS con shapefile de municipios (geopandas).
- CONFIG: `ARCHIVOS_FIRMS` (lista), `SHAPEFILE_MUNICIPIOS`, `DEPARTAMENTO`,
  `ARCHIVO_DIVIPOLA` (fallback).
- Añade `municipio` y `CODIGO_MUNICIPIO`. El código sale del campo del shapefile
  (`ADM2_PCODE` tipo `CO76001` → limpia el `CO`) o, si no existe, del cruce por
  nombre con DIVIPOLA.
- Puntos fuera de todo municipio quedan con `municipio` NaN (NO se eliminan aquí).
- Salida: `datos/intermedios/firms/<depto>/con_municipio/{modis,viirs}.csv`.

## `codigo/2_firms/2_depurar_hotspots.py`

Filtra hotspots. CONFIG: `ARCHIVOS_ENTRADA` (lista), `UMBRAL_MODIS` (def. 30).
- Filtro 1: `type == 0` (fuego de vegetación; descarta volcán/estática/agua).
- Filtro 2: `confidence`. Decide por tipo de dato: categórica (`l/n/h`, VIIRS)
  descarta `l`; numérica (MODIS) aplica umbral.
- Sensor detectado por CONTENIDO de `instrument` (`SNPP`→VIIRS, `MODIS`→MODIS),
  no por nombre de columna.
- Conserva todas las demás columnas (incl. `municipio`, `CODIGO_MUNICIPIO`).
- Salida: `datos/intermedios/firms/<depto>/depurado/{modis,viirs}.csv`.

## `codigo/2_firms/3_separar_dentro_fuera_depto.py`

Separa registros con/sin municipio. CONFIG: `ARCHIVOS_ENTRADA` (lista).
- `dentro_depto/{modis,viirs}.csv`: municipio no vacío.
- `fuera_depto/{modis,viirs}.csv`: municipio NaN/vacío (puntos de las esquinas del
  bounding box que caen en deptos vecinos o agua). Sirven para verificar en QGIS.

## `codigo/2_firms/4_agrupar_eventos.py` y `4b_barrido_parametros.py`

ST-DBSCAN espacio-temporal (dos umbrales, condición AND vía BallTree haversine).
- Parámetros: `EPS_KM`, `EPS_DIAS`, `MIN_SAMPLES`, `DEPARTAMENTO`. Override por
  CLI: `python codigo/2_firms/4_agrupar_eventos.py 2.0 3.0 1 valle` (el depto del CLI
  cambia también las entradas, no solo la carpeta de salida).
- Dos umbrales = condición conjunta: vecinos si <eps_km Y <eps_dias. Los clusters
  crecen por encadenamiento (por eso pueden durar más que eps_dias; ver
  decisiones-tesis.md).
- `min_samples=1` → sin ruido (cada punto aislado es su propio evento).
  `min_samples>1` → puntos aislados quedan como ruido (evento_id -1, se descartan
  de eventos.csv pero siguen en hotspots_evento.csv).
- Salidas en `datos/procesados/eventos/<eps_km>_<eps_dias>_<min_samples>/<depto>/`:
  - `eventos.csv`: un registro por evento (evento_id, fecha_inicio, fecha_fin,
    duracion_dias, n_detecciones, centroide_lat/lon, municipio, CODIGO_MUNICIPIO,
    frp_max/medio, sensores). fecha_inicio=min y fecha_fin=max de acq_date del
    cluster. ALIMENTA el dNBR.
  - `hotspots_evento.csv`: hotspots originales con su evento_id (trazabilidad).
- Modo barrido: `python codigo/2_firms/4b_barrido_parametros.py barrido` corre
  `COMBINACIONES` y escribe `resultados/barrido/barrido_metricas.csv` con métricas descriptivas (n_eventos, ruido,
  tamaños, duraciones, unitarios) y, si se dan `ARCHIVO_IDEAM`/`ARCHIVO_UNGRD`,
  validación externa (concordancia por código+mes).

## `codigo/2_firms/5_validar_concordancia.py`

Cruza eventos FIRMS vs IDEAM/UNGRD por `CODIGO_MUNICIPIO + anio_mes`.
- `norm_codigo` normaliza el código (quita `.0`, `CO`, deja dígitos).
- Genera en `resultados/concordancia/`: `concordancia_mensual.csv`, `serie_temporal.png`
  y tres matrices 2x2 (`matriz_ungrd/ideam/ambos.png`) con % de coincidencia.
- Las 4 categorías: ambos (validado), solo_firms (subregistro oficial o falso
  positivo), solo_oficial (satélite no detectó), ninguno.

## `codigo/1_fuentes_oficiales/graficar_oficiales.py`

Descriptivas de los oficiales limpios, a `resultados/graficas_oficiales/`.
4 individuales por fuente (top 15 depto por
ha y por ocurrencias; líder anual por ha y por ocurrencias) + 4 comparativas
(IDEAM vs UNGRD por depto y anuales).

## `codigo/3_gee/exportar_dataset_dnbr.py` (API Python)

Exporta el dataset. Filtran por `MIN_INSTANCIAS` (parametrizable) y por el modo
(hectáreas>0 o hectáreas==0), saltan eventos sin escenas HLS en pre o post.
- Parámetros de la corrida (`exportar_dataset_dnbr.py`, también en el bloque CONFIG):
  `min_instancias` posicional (def. 20), `--max-eventos N` (tope de eventos EXPORTADOS,
  def. 1000; los descartes no gastan cupo) y `--modo {quemado,sin_quemadura}`.
- `--eventos-de-log <log.csv>` exporta solo los eventos con `procesado == Si` de un log
  anterior. Es la forma de reproducir el dataset de la tesis: el tope se llenó
  recorriendo un asset de GEE en orden creciente de duración, con empates en un orden
  interno de GEE que no se puede repetir. La lista exacta está en
  `resultados/logs_descarga/descarga_imagenes_1000_30m.csv`.
- `--modo sin_quemadura` exporta los NEGATIVOS (eventos con 0 ha) para equilibrar
  el dataset; la máscara se escribe cruda (todo ceros, sin `selfMask`, que dejaría
  el .tif enmascarado entero). Ambos modos usan las mismas dos carpetas de Drive:
  un evento o tiene hectáreas o no, nunca las dos, así que no hay colisión.
- **Puerta de cobertura `MIN_COBERTURA` (0.90)**: se descarta el evento si el
  composite POST o el dNBR tienen menos de esa fracción de píxeles válidos. Es el
  filtro que faltaba: un recorte sin imagen da dNBR nulo → 0 ha, y sin la puerta
  el modo `sin_quemadura` exportaba .tif vacíos creyendo que eran terreno sin
  quemar. `cobertura_post` mide la calidad de la IMAGEN, `cobertura_dnbr` la de la
  ETIQUETA (necesita PRE y POST a la vez); ambas quedan en el log.
- **L30 + S30 fusionadas** (`coleccion_hls`). Con solo S30 se perdía todo lo
  anterior a 2015-11 (HLSS30 no existe antes) y el composite quedaba con huecos.
  No hay penalidad de resolución: HLS entrega ambas en la misma grilla de 30 m.
- **`ESCALA = 30`** (nativa de HLS; B8A/B11/B12 vienen ya remuestreadas a 30 m en
  el producto armonizado) y es el GSD con el que se preentrenó Prithvi-EO-2.0.
  Exportar a 20 m solo duplicaba píxeles: el 34% de los vecinos salían idénticos.
- **`BUFFER_METROS = 10200`** → lado 20.4 km → ~680 px a 30 m → 3x3 teselas de
  224 tras el recorte del teselado. La ventana grande es la fuente principal de
  NEGATIVOS: la cicatriz ocupa los mismos metros, así que las teselas de más son
  sabana sin quemar de la misma escena, fecha y calidad.
- Por defecto lee `eventos.csv` en local y lo filtra por `MIN_INSTANCIAS` antes de
  subirlo, lo que evita el error de payload > 10 MB de la API. `USAR_ASSET=True` lee
  en cambio un asset de tabla `projects/<proyecto>/assets/<ASSET_NOMBRE>`.
- Proyecto de Google Cloud: variable de entorno `EE_PROJECT` o `--proyecto`
  (`inicializar_ee()`, que reutilizan los otros dos scripts de `3_gee/`).
- Área = `punto.buffer(BUFFER_METROS).bounds()` (cuadrado).
- Entrada = POST (todas las bandas HLS, `toFloat`); máscara = dNBR≥umbral (`toByte`).
- Salida: dos carpetas PLANAS `CARPETA_IMAGES` y `CARPETA_MASKS`, archivos
  `evento_XXXX.tif` emparejados por nombre. `description` de la tarea sí es único
  (`img_`/`mask_`); `fileNamePrefix` es el mismo en ambas.

- **Otra región** (transferencia al Valle): `--csv-eventos <eventos.csv>` usa la vía
  CSV local; `--carpeta-images`, `--carpeta-masks` y `--log` evitan pisar lo de
  Vichada (los `evento_id` de cada departamento empiezan en 0). Corrida del Valle:
  `5 --csv-eventos datos/procesados/eventos/5.0_3.0_3/valle/eventos.csv
  --carpeta-images valle_images_30m --carpeta-masks valle_masks_30m
  --log resultados/logs_descarga/descarga_imagenes_valle.csv`.

## Transferencia Vichada → Valle (prueba externa, sin reentrenar)

- `codigo/3_gee/cobertura_eventos.py`: ESA WorldCover 2021 + SRTM en cada hotspot
  de los eventos (≥5 detecciones) → `cobertura_eventos.csv` con
  `estrato_cobertura` = cultivo (≥50 % de hotspots en la clase 40; en el Valle es
  sobre todo caña) u otra.
- `codigo/4_dataset/teselar_dataset.py --tanda <carpeta> --csv-eventos <csv> --solo-test`:
  todo a test, sin negativos (como el test de Vichada). Sin argumentos sigue usando CONFIG.
- `codigo/5_modelos/transferencia_valle.ipynb` (Colab): copia el `stats.json` de
  Vichada al data_root del Valle, corre `analisis_tamano.py --splits test` con las
  18 corridas finales y luego `evaluar_transferencia.py`.
- `codigo/5_modelos/evaluar_transferencia.py` (CPU): con los histogramas por tesela
  de las dos regiones, caída Valle − Vichada por modelo y diferencia de diferencias
  por par, con bootstrap de eventos; por estrato de cobertura. Umbral = el de val
  de Vichada.

## `codigo/3_gee/exportar_pre_evento.py` (API Python)

Exporta la imagen PRE-evento de las predicciones de `predecir.py` (por defecto solo
las `peor_*` de `event_images_30m_20_4km/top_predictions`), para ver si la quemadura
de la etiqueta ya estaba antes o si la PRE tiene nubes/huecos.
- Composite idéntico al PRE del dNBR: reutiliza `coleccion_hls`, `DIAS_PRE` e
  `inicializar_ee` de `exportar_dataset_dnbr.py`; las fechas salen de `eventos.csv`.
- Grilla: `crs` + `crsTransform` del GeoTIFF de cada predicción → 224×224, píxel a
  píxel sobre la predicción, la tesela y su máscara.
- Salida: carpeta plana de Drive `pre_evento_peores`, archivos `<rango>_<tesela>.tif`
  (mismo prefijo que la predicción). Bajarla y copiarla a `top_predictions/pre_images/`.
- `--dry-run` lista las teselas con su fecha y nº de escenas PRE sin lanzar tareas;
  `--rangos mejor,peor` incluye también las mejores.

## `codigo/5_modelos/extraer_originales_top.py`

Copia la imagen y la máscara de cada predicción de `top_predictions` desde
`dataset_teselado/test/` a `top_predictions/images/` y `masks/`, con el mismo prefijo
que la predicción. Si la tesela no trae transform, le pone el de su predicción.

## `codigo/5_modelos/calibrar_umbral.py`

Para corridas ya entrenadas: recarga cada `best.pt`, busca en **validación** el umbral
que maximiza IoU y evalúa val y test a ese umbral, sin re-entrenar. Escribe
`umbral_val`, `val_umbral_val` y `test_umbral_val` en el `resumen.json` y regenera
`grid_resultados.csv`. `--data-root` tiene que ser el mismo dataset del entrenamiento
(su `stats.json` define la normalización). Ver `docs/grid-search.md`, ronda 2.

## `codigo/4_dataset/clasificar_fuga.py` (local)

Marca cada tesela de val y test como limpia o contaminada según si comparte terreno y
temporada con alguna tesela de train. El split por zonas no tiene franja de separación
y las imágenes de ~20 km cruzan la frontera de su celda. Escribe
`dataset_teselado/fuga_teselas.csv`, que se sube al Drive para la sección 17 del notebook.

- Huellas exactas: `transform` del evento padre más el offset `(xi*224, yi*224)` del
  nombre. Las teselas se leen del zip (solo los nombres), así que la etiqueta
  corresponde a lo que vieron los modelos.
- Temporada: los intervalos dNBR `[fecha_inicio − 40 d, fecha_fin + 40 d]` se cruzan.
  Son las ventanas PRE/POST de `exportar_dataset_dnbr.py`.
- Tres definiciones anidadas: `cicatriz` (≥ 10% del quemado de la tesela está marcado
  como quemado en train, misma temporada) ⊂ `principal` (cruce + misma temporada) ⊂
  `territorio` (cruce, cualquier fecha).
- Necesita `images/` y `masks/` de la tanda (eventos padre). Tarda segundos.

## `codigo/5_modelos/evaluar_por_grupo.py` (Colab)

Con `fuga_teselas.csv`, calcula las métricas de test de cada corrida por grupo
(completo, limpia y contaminada, en las tres definiciones): AUC-PR y AUC-ROC, e IoU y F1 a
0.5 y al umbral de val. El test no cambia: mismas teselas, modelos y umbrales. El grupo
`completo` debe reproducir el test del `resumen.json` (control). Lo llama la sección 17
del notebook.

## `codigo/4_dataset/franja_separacion.py` (local)

Franja de separación entre train y val/test **sin re-teselar**: lista las teselas de
train que, en la misma temporada (intervalos dNBR cruzados), quedan sobre una tesela de
val/test o a menos de 112 px (~3.4 km) de ella. Escribe
`dataset_teselado/excluir_train_franja.csv` (se sube al Drive) y `reporte_franja.txt`.
Resultado: 875 teselas de train fuera (13.9%, 14.3% del quemado). Val y test no cambian.

Verifica que, con el train que queda, ninguna tesela de val/test tenga train de la misma
temporada a menos de 112 px; si quedara alguna, el script falla. Re-clasificar con
`clasificar_fuga.py` sobre ese train da 0 teselas `principal` y 0 `cicatriz`. `--buffer-px`
cambia el ancho.

`train.py`/`grid_search.py` la aplican con `--excluir-train <csv>`. `dataset.py` no
carga esas teselas, y `resumen.json` registra `n_train`, `n_train_excluidas` y la lista.

## `codigo/5_modelos/tabla_final.py` y `curvas.py` (Colab)

- `tabla_final.py`: la lógica de la tabla 13.4 como función. Decide por val AUC-PR
  medio, elige de cada modelo la semilla con mejor val y reporta el test (media ±
  desviación). La usa la sección 15.5 para `runs_limpio`.
- `curvas.py`: figuras de AUC-PR de validación y de pérdida (train y val) por época, con
  un panel por modelo y el mismo eje. El color identifica al modelo y el estilo de línea
  a la semilla; el punto marca el epoch elegido. Guarda los PNG y `curvas_resumen.csv`.
  La usa la sección 15.6.

## `codigo/5_modelos/prithvi/` (Prithvi-EO-2.0-300M-TL con TerraTorch)

Detalle completo, procedencia de cada decisión y diseño de experimentos en
`docs/experimentos-prithvi.md`. Referencias en `docs/referencias.bib`.

- `preparar_splits_prithvi.py`: valida `dataset_teselado/` (224×224, 7 bandas,
  sin NaN, máscara ⊂ {0,1}) SIN reteselar. Escribe `splits/{train,val,test}.txt`
  (nombres sin extensión) y `teselas_prithvi.csv` (una fila por tesela con
  `evento_id` y `frac_quemado`, que es la base del few-shot por eventos).
  Uso: `python preparar_splits_prithvi.py [--data-root /content/dataset_teselado]`.
- `train_gfm.py`: entrena Prithvi (ajuste completo o congelado) y Clay (congelado)
  con el protocolo de los tradicionales (pérdida, selección por val AUC-PR, umbral
  calibrado en val, franja). Lo llaman `prithvi_finetuning.ipynb`, `prithvi_metadatos.ipynb`
  y `fewshot.ipynb`.
- `modelo_prithvi.py`, `modelo_clay.py`: encoder + UperNet de cada GFM. Clay extrae su
  encoder de `made-with-clay/Clay` v1.5 con `preparar_pesos()`.
- `modelo_burnscars.py`, `zeroshot_burnscars.py`: Prithvi-EO-2.0-300M-BurnScars
  evaluado sin reentrenar (zero-shot).
- La vía YAML/LightningCLI de TerraTorch (`configs/`, `planificadores.py`) no se usó en
  la tesis y no está en el repo público.

## `codigo/5_modelos/inferir.py`

Aplica una corrida (`best.pt` + `resumen.json`) a un GeoTIFF nuevo de 7 bandas HLS, sin
máscara. Parte la imagen en ventanas de 224, imputa los NaN como el teselado, reutiliza
`cargar_corrida.py` para el modelo y su normalización (`stats.json` del train) y escribe
un GeoTIFF con la probabilidad y la máscara binaria al `umbral_val`. Sirve para los
seis modelos; Clay necesita `--pesos-clay`.
