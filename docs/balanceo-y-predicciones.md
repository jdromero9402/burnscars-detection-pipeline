# Balanceo del train + predicciones georreferenciadas

> Bitácora de trabajo, escrita mientras se corrían los experimentos. Las cifras
> finales están en `resultados/metricas_modelos/` y en el README.

## Contexto

El teselado deja **76.8% de teselas con quemadura en train**, fuera del rango 40–70%
que el propio `teselar_dataset.py` declara sano, y la tanda de 30 m se teseló sin
negativos dedicados (`images_no_HA/` no existe). Los tres modelos del benchmark
sobre-segmentan — recall > precision en los tres —, que es el síntoma esperable de
ver poco terreno limpio.

Aparte, dos cosas no existían: un inventario por tesela (todo el logging de
`teselar_dataset.py` es por evento) y las predicciones del modelo (`evaluar()` en
`train.py` acumula métricas y descarta los logits).

## Scripts nuevos

| Script | Dónde corre | Qué hace |
|---|---|---|
| `codigo/4_dataset/inventario_teselas.py` | **local** | Una fila por tesela: área quemada + `crs`/`transform` reconstruidos |
| `codigo/4_dataset/balancear_dataset.py` | Colab o local | Train 50/50 en carpeta nueva |
| `codigo/5_modelos/predecir.py` | Colab | 10 mejores + 10 peores del test como GeoTIFF |

## 1. Inventario (una sola vez, en local)

```
python codigo/4_dataset/inventario_teselas.py
```

Produce `dataset_teselado/inventario_teselas.csv` (8991 filas, 1.5 MB) con
`frac_quemado`, `ha_quemadas` y los seis coeficientes del `transform` por tesela.

**Corre en local porque necesita los eventos completos de `images/`**, que no se suben
a Colab. Las teselas se escribieron sin `transform` (`teselar_dataset.py:501` lo
elimina a propósito), así que abiertas en QGIS caen en el origen con matriz identidad.
El transform real es reconstruible de forma exacta: el nombre `evento_XXXX_{yi}_{xi}`
da la posición en la grilla, el stride es igual al tile (224, sin solape) y el recorte
a múltiplo no mueve la esquina superior-izquierda, así que la ventana es
`(xi*224, yi*224, 224, 224)` sobre el evento padre.

Verificado: las 8991 reconstrucciones coinciden **bit a bit** con el transform
recalculado desde el padre, y los conteos reproducen `tiling_reporte.csv`
(train 4833/1460, global 6788/2203).

Este CSV es lo único extra que hay que subir al Drive. Lleva las dos cosas que el zip
no tiene: con qué balancear y con qué georreferenciar.

## 2. Balanceo (en Colab, sección 5.5 del notebook)

```
python balancear_dataset.py --data-root /content/dataset_teselado \
    --salida /content/dataset_teselado_balanceado \
    --n-positivas 3000 --n-negativas 3000 --umbral-ha 10 --semilla 42
```

| | antes | después |
|---|---|---|
| teselas de train | 6293 | 6000 |
| con quemadura | 4833 (76.8%) | 3000 (50.0%) |
| sin quemadura | 1460 | 3000 (1460 reales + 1540 giradas) |
| teselas reales únicas | 6293 | 4460 (**−29%**) |
| píxeles quemados | 4.640% | 4.631% |

**Positivas:** se ordenan por área y se cortan en 3000. El umbral no se busca
iterando; ordenar y cortar da la misma respuesta de forma exacta. Sale en **1.77% del
área ≈ 80 ha**, y descarta 1833 teselas de entre 10 y 80 ha (las cicatrices pequeñas).

**Negativas:** las 1460 reales más 1540 copias con el grupo diédrico D4 sin la
identidad (3 rotaciones, 2 reflexiones, 2 transpuestas), repartidas por rondas para que
ninguna tesela se repita más de lo necesario. La misma transformación se aplica a
imagen y máscara.

**Frontera en 10 ha:** es el `UMBRAL_QUEMADO = 0.00222` que ya usa el teselado, así que
no hay que justificar un criterio nuevo. La máscara de cada tesela no se toca: llamar
"negativa" a una tesela con 3 ha quemadas es contabilidad para armar el 50/50, y el
modelo sigue viendo esos píxeles como quemados.

**Val y test se copian byte a byte.** Recortarlos o aumentarlos cambiaría su
prevalencia y el AUC-PR dejaría de ser comparable con `comparativo_1.csv`; y no deben
entrar teselas sintéticas donde se mide.

Salidas: `manifiesto.csv` (una fila por tesela con su origen y el giro aplicado),
`reporte_balanceo.txt` y una copia de `inventario_teselas.csv`.

Después hay que **recalcular `stats.json`** sobre el dataset nuevo: es la
normalización z-score y se deriva de train. La sección 7 del notebook ya lo hace.

### Dos advertencias para el documento

- Las 1540 copias son **sobremuestreo de la clase negativa**, no información nueva:
  `dataset.py:53-65` ya aplica flips y rot90 aleatorios a train en cada época, así que
  el modelo ya veía cada tesela en orientaciones variadas.
- El balance **no reduce el desbalance a nivel de píxel** (4.640% → 4.631%): descartar
  teselas de poca quemadura sube la densidad y añadir negativas la vuelve a diluir. El
  de píxel es el que gobierna la pérdida Dice+BCE y la línea base del AUC-PR. Lo que
  corrige es la frecuencia con que el modelo ve terreno limpio, que es la hipótesis
  sobre la sobre-segmentación.

Train quedará al 50% de teselas quemadas y test al 76%. Es un desajuste deliberado, el
mismo razonamiento que reponderar clases. A nivel de píxel las prevalencias siguen
casi iguales (4.631% vs 4.139%), así que el desplazamiento de calibración es pequeño y
el AUC-PR sigue siendo comparable.

## 3. Predicciones (en Colab, sección 11.6)

```
python predecir.py --run-dir runs/unet_final --data-root /content/dataset_teselado_balanceado \
    --split test --top 10 --amp
```

Recarga `best.pt` (que ya trae dentro el nombre de la arquitectura), recorre el test y
exporta las 10 teselas mejor y peor segmentadas según su soft Dice. Cada GeoTIFF trae 4 bandas, **todas
`float32`** porque un GeoTIFF admite un solo dtype para todas sus bandas:

| banda | contenido |
|---|---|
| 1 `prob` | probabilidad (sigmoid del logit) |
| 2 `binaria` | `prob >= umbral` |
| 3 `verdad` | máscara real |
| 4 `error` | 0=TN, 1=TP, 2=FP, 3=FN |

El `crs` y el `transform` salen del inventario. Sin él las salidas se escriben igual,
pero sin georreferenciar (y el script lo avisa).

Detalles de diseño:

- **Dos pasadas.** La primera calcula las métricas de cada tesela; la segunda re-infiere
  solo las 20 elegidas. No se sabe cuáles son las mejores hasta terminar la primera, y
  retener 1349 mapas de probabilidad en memoria no hace falta para escribir 20.
- **El ranking es por soft Dice, no por IoU.** El IoU se mide sobre la binaria: en los
  incendios pequeños el modelo no pasa de 0.5 en ningún píxel, la binaria queda vacía
  y el IoU es exactamente 0. Decenas de teselas empataban ahí y el desempate por nombre
  elegía las "peores" al azar, todas con la capa binaria en ceros. El soft Dice usa la
  probabilidad continua, con la misma fórmula que el término Dice de la pérdida:
  `(2·Σ(prob·verdad) + 1) / (Σprob + Σverdad + 1)`. No empata en 0: separa "casi lo
  detectó" (prob 0.3–0.5 sobre el quemado) de "no lo vio" (prob ≈ 0). El nombre de
  cada archivo lleva los dos: `mejor_01_evento_0123_1_2_sd0.874_iou0.812.tif`.
- **Métricas por tesela** con reducción `dim=(1,2,3)`. `SegMetrics` acumula a nivel de
  dataset y no se puede descomponer. Ojo: el promedio de los IoU por tesela **no** es
  el IoU del conjunto que reporta `resumen.json`.
- **Las teselas sin quemadura real se excluyen del ranking**: lo que se quiere ver es
  cómo segmenta el quemado. Siguen apareciendo en `ranking_test.csv`, que trae las 1349
  con su soft Dice e IoU. `--incluir-vacias` las deja competir; entonces las falsas
  alarmas sobre terreno sin quemar pasan a las peores.
- `resumen_predicciones.json` cuenta cuántas teselas con quemado real tienen IoU = 0 y
  cuántas de ellas tienen la binaria vacía: el empate que motivó el cambio de criterio.
- No se ejecuta dentro de `train.py`: ahí se dispararía en las 15 corridas del grid.

### Revisar las peores

- **Qué tan comunes son** (celda de resumen de la 11.6): % de teselas con quemado real
  cuyo soft Dice es menor o igual al de la `peor_10`, más los cortes 0.1 / 0.2 / 0.3.
- **Con los otros modelos** (sección 11.7): `predecir.py --teselas-de <carpeta>
  --rangos peor` no elige mejores/peores propias, sino que predice las teselas que
  exportó otro modelo (las lee del nombre de los `.tif`) y conserva su rango, así que
  `peor_03` es la misma tesela en los tres modelos. Se corre con la mejor configuración
  del grid de cada modelo (por AUC-PR de validación) y escribe en
  `<run final>/predicciones/peores_<modelo>/`. Si los tres fallan en una tesela, el
  problema apunta a la tesela o a la etiqueta; si falla solo el modelo final, al modelo.
- **Imagen PRE-evento** (`codigo/3_gee/exportar_pre_evento.py`, en local): exporta a
  Drive el composite PRE del dNBR de cada `peor_*`, en la grilla exacta de la tesela.
  Ver `docs/scripts.md`.

## Verificación

`prueba_sintetica.py` (sección 11.1 del notebook) cubre los dos scripts de punta a
punta sobre datos sintéticos: cupos exactos, que las positivas elegidas sean las de
mayor área, que imagen y máscara reciban la misma transformación, que val/test salgan
byte-idénticos, que el GeoTIFF tenga sus 4 bandas nombradas y georreferenciadas, y que
la banda de error concuerde con la binaria y la verdad.
