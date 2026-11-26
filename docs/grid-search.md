# Grid search de hiperparámetros + métricas AUC

> Bitácora de trabajo, escrita mientras se corrían los experimentos. Las cifras
> finales están en `resultados/metricas_modelos/` y en el README.

Cómo correr `codigo/5_modelos/grid_search.py` en Colab repartido por modelo, y
qué cambió en `metrics.py` y `train.py`.

## Qué se añadió

| Archivo | Cambio |
|---|---|
| `metrics.py` | AUC-PR (principal) y AUC-ROC por histograma de probabilidades |
| `train.py` | Flags `--w-dice` y `--warmup-epochs`; AUC en `history.csv` y `resumen.json` |
| `grid_search.py` | Nuevo: corre las configuraciones y arma `grid_resultados.csv` |
| `prueba_sintetica.py` | Nuevo: prueba de humo con datos sintéticos (2 min) |
| `benchmark_areas_quemadas.ipynb` | Sección 11 (grid) + AUC en el cuadro y las curvas |

### AUC-PR como métrica principal

El IoU y el F1 se miden a un umbral fijo (0.5) y son sensibles a dónde queda
ese corte. Los tres modelos base sobre-segmentan (recall > precision), así que
buena parte de la diferencia entre ellos es dónde cae el umbral, no qué tan bien
ordenan los píxeles. El **AUC-PR** mide lo segundo: es independiente del umbral
y su línea base es la prevalencia de píxeles quemados, no 0.5. Con desbalance
fuerte es la métrica correcta. El **AUC-ROC** se reporta como secundaria porque
bajo desbalance es optimista (los verdaderos negativos dominan el FPR).

**Cómo se calcula sin reventar la memoria:** guardar la probabilidad de cada
píxel del set de evaluación son decenas de millones de floats. En vez de eso se
acumula un histograma de probabilidades por clase (1000 bins entre 0 y 1) y las
curvas PR y ROC se derivan de los acumulados: barrer los bins de mayor a menor
probabilidad equivale a barrer umbrales. La memoria es constante (dos vectores
de 1000 enteros) en lugar de O(n_píxeles).

Validado contra `sklearn` con distribuciones de prevalencia 0.5%–20%: con 1000
bins el error es ~1e-4; con 100 bins sube a ~2e-3. Por eso 1000 y no 100 — el
costo de memoria es el mismo y las probabilidades de un modelo entrenado se
apelotonan en los extremos, que es justo donde se define la curva PR.

### Flags nuevos de `train.py`

Los dos tienen default que **reproduce el comportamiento actual**, así que
`train.py` suelto sigue funcionando igual que antes:

- `--w-dice 0.5` — peso de Dice en la pérdida; BCE recibe `1 - w_dice`.
- `--warmup-epochs 0` — épocas de warmup lineal del LR antes del cosine. Con
  valor > 0 se encadena `LinearLR` (de lr/100 hasta lr) y luego
  `CosineAnnealingLR` sobre las épocas restantes.

## Las 15 corridas

Se varía **un eje a la vez** desde la config base, no producto cartesiano: con
50 épocas por corrida el cartesiano es inviable en Colab, y para la tesis
interesa el efecto de cada hiperparámetro, no el óptimo global.

**Grupo CNN** (se corre para `unet` y `deeplab` → 10 corridas):

| id | lr | batch | w_dice | weight_decay | warmup | qué mueve |
|---|---|---|---|---|---|---|
| C1 | 6e-4 | 16 | 0.5 | 1e-4 | 0 | base |
| C2 | 3e-4 | 16 | 0.5 | 1e-4 | 0 | lr menor |
| C3 | 1e-3 | 16 | 0.5 | 1e-4 | 0 | lr mayor |
| C4 | 6e-4 | 8 | 0.5 | 1e-4 | 0 | batch menor |
| C5 | 6e-4 | 16 | 0.7 | 1e-4 | 0 | más peso a Dice |

**Grupo SegFormer** (solo `segformer` → 5 corridas):

| id | lr | batch | w_dice | warmup | qué mueve |
|---|---|---|---|---|---|
| S1 | 6e-4 | 16 | 0.5 | 0 | base |
| S2 | 3e-4 | 16 | 0.5 | 0 | lr menor |
| S3 | 1e-4 | 16 | 0.5 | 5 | lr bajo + warmup |
| S4 | 6e-4 | 8 | 0.5 | 5 | batch menor + warmup |
| S5 | 3e-4 | 16 | 0.7 | 0 | lr menor + más Dice |

Todas con `epochs=50`, `patience=8` (más corta que las 12 de la corrida final:
la búsqueda quiere tendencias, no el modelo definitivo), `semilla=42` y AMP.

**Total: 15 corridas.** El ganador se re-entrena después con `train.py` y la
paciencia larga.

## Estimación de tiempo (T4, a partir de la corrida base)

De `resultados/metricas_modelos/comparativo_1.csv`: U-Net 77.8 min / 50 épocas =
**1.56 min/época**; DeepLab 53.6 min / 40 épocas = **1.34**; SegFormer 49.1 min /
36 épocas = **1.36**.

Con `patience=8` una corrida corta entre ~35 y 50 épocas (~40 típicas):

| modelo | por corrida | 5 corridas | peor caso (50 ép.) |
|---|---|---|---|
| unet | ~62 min | **~5.2 h** | 6.5 h |
| segformer | ~54 min | **~4.5 h** | 5.7 h |
| deeplab | ~54 min | **~4.5 h** | 5.6 h |
| | | **~14 h** | ~18 h |

Las configs de batch 8 (C4/S4) tardan ~10–20% más por época (más pasos por
época). El histograma del AUC añade un costo despreciable.

## Orden sugerido: una sesión de Colab por modelo

Cada bloque cabe en una sesión; ninguno entra completo en el límite de la capa
gratuita, ver abajo cómo partirlo más.

1. **`unet`** — es el líder actual (IoU 0.533), su config ganadora es la
   referencia contra la que se compara todo lo demás.
2. **`segformer`** — el que más margen tiene (1/7 de parámetros y quedó a 0.013
   del U-Net), y es el contraste arquitectónico con Prithvi. Las configs con
   warmup son las que pueden moverlo.
3. **`deeplab`** — el más flojo de los tres. Si falta tiempo, es el que se
   recorta sin perder el argumento de la tesis.

### Desde el notebook

Todo esto está cableado en `benchmark_areas_quemadas.ipynb`, **sección 11**. Lo
único que hay que hacer a mano es subir al Drive los dos scripts nuevos junto a
los otros cinco: `grid_search.py` y `prueba_sintetica.py` (la celda de montar el
Drive verifica los 8 archivos y dice cuáles faltan).

La carpeta del Drive es `Mi Unidad/incendios_forestales`, que en la ruta de Colab se
escribe `/content/drive/MyDrive/incendios_forestales` — **`MyDrive`, no `Mi Unidad`**:
el punto de montaje va siempre en inglés, sin importar el idioma de la interfaz.
Si la ruta no existe, la celda busca el zip por el Drive y dice dónde está.

Sección 11.1 corre la prueba de humo (~2 min). Las celdas de 11.2 son una por
modelo; corre **una por sesión**. 11.3 lee el CSV y 11.4 arma el comando para
re-entrenar al ganador con la paciencia larga.

Si el benchmark ya se corrió antes, las **secciones 8–10 se pueden saltar**: la
config base del grid (C1 / S1) es la misma del benchmark, así que el grid la
re-entrena igual y encima le calcula el AUC-PR, que las corridas viejas no
tienen. La única diferencia es `patience` (8 en el grid, 12 en el benchmark), así
que C1 puede cortar antes: compara corridas del grid entre sí, no una del grid
contra la tabla vieja.

El comando que emiten esas celdas es:

```python
!python grid_search.py --data-root /content/dataset_teselado \
    --out-root /content/runs_grid \
    --mirror-dir /content/drive/MyDrive/incendios_forestales/runs_grid \
    --only unet --epochs 50 --patience 8
```

**Por qué `--out-root` local y `--mirror-dir` en Drive, y no `--out-root` en
Drive directamente:** `train.py` guarda `best.pt` cada vez que mejora el IoU de
validación, o sea hasta 50 veces por corrida, ~100 MB cada una. Escribir eso
sobre el FUSE de Drive costaría más que el propio entrenamiento. El espejo copia
la corrida **una sola vez, al terminar**: 15 copias en total (~1 GB).

Si Colab se desconecta, relanza **la misma celda**: el grid recupera del espejo
lo ya hecho (incluso en una sesión nueva, con `/content` borrado) y sigue donde
iba. Se pierde a lo sumo la corrida en curso.

**Si la sesión se corta a las ~4 h** (capa gratuita), parte cada modelo en dos:

```python
!python grid_search.py ... --only unet --configs C1,C2,C3
# sesión siguiente, mismo out-root y mismo mirror-dir:
!python grid_search.py ... --only unet --configs C4,C5
```

Ver el plan sin ejecutar nada: `--dry-run`. Correr los tres modelos seguidos:
`--models unet,deeplab,segformer` (default).

## Salidas

```
runs_grid/
  grid_resultados.csv          una fila por corrida, ordenado por AUC-PR desc
  unet/C1/{best.pt,history.csv,resumen.json}
  unet/C2/...
```

`grid_resultados.csv` trae `model, config_id`, los hiperparámetros
(`lr, batch_size, w_dice, weight_decay, warmup_epochs, epochs, patience,
semilla, params_M`) y las métricas de test (`test_iou, test_f1, test_precision,
test_recall, test_auc_pr, test_auc_roc`) más `best_epoch, val_iou_best,
duracion_min`.

Se reescribe **después de cada corrida**, no al final: una desconexión de Colab
no pierde la tabla de lo ya corrido. Al terminar, el script imprime la tabla
ordenada y señala el mejor por AUC-PR (principal) y el mejor por IoU.

Notas de operación:

- **Idempotente**: una corrida con `resumen.json` se salta. Relanzar el mismo
  comando reanuda.
- Una corrida que falle (p. ej. OOM con batch grande) no tumba el resto: se
  registra y el grid sigue; al final se listan las fallidas.
- `history.csv` ahora trae `val_auc_pr` y `val_auc_roc` por época. El LR que se
  registra es el **usado en esa época** (antes se guardaba el de la siguiente,
  porque se leía después de `scheduler.step()`); con warmup la diferencia se
  nota, por eso se corrigió.
- La selección del mejor epoch dentro de una corrida **sigue siendo por IoU de
  validación** (no se cambió). El AUC-PR se usa para comparar corridas entre sí.
  Desde la ronda 2 existe `--seleccion auc_pr` (ver abajo); el default sigue
  siendo `iou`, así que la ronda 1 se reproduce igual.

---

# Ronda 2: pérdida, duración, muestreo y umbral

## Qué dijo la ronda 1 (U-Net, dataset balanceado)

| | C1 | C2 | C4 | C5 | C3 |
|---|---|---|---|---|---|
| **val AUC-PR** | **0.424** | 0.418 | 0.415 | 0.402 | 0.395 |
| val IoU | 0.304 | 0.303 | 0.299 | 0.287 | 0.280 |
| best_epoch | 41 | 46 | 49 | 46 | 10 |

- lr, batch y w_dice mueven el resultado en ±0.01: **no son el cuello de botella**.
- El best_epoch cae en 41–49 de 50 con un cosine que llega a 0 en la 50: el modelo
  sigue mejorando cuando el LR ya se acabó.
- Recall > precision en todas: el umbral 0.5 no es el óptimo.
- Más peso a Dice (C5) empeoró. Lo que hay que cambiar es la forma de la pérdida, no
  su peso.

## Regla de selección

Toda decisión (dataset, config, pérdida, umbral, epoch) se toma con **validación**:
AUC-PR de val como criterio principal e IoU de val para desempatar. El test se mira
**una sola vez**, con el modelo final ya elegido. El CSV sigue trayendo las columnas
`test_*` de cada corrida porque el código las calcula, pero no se usan para decidir.

## Por qué val da tan por debajo de test (0.30 vs 0.44)

No es sobreajuste. El split es por zona geográfica (`teselar_dataset.py`), y val
quedó con **incendios más pequeños** que train y test. Datos de `tiling_log.csv`
(tanda 30 m):

| split | eventos | zonas | ha/evento (mediana) | eventos > 2000 ha | % px quemados | % teselas quemadas |
|---|---|---|---|---|---|---|
| train | 700 | 17 | 1428 | 37.7% | 4.64 | 76.8 |
| val | 150 | 10 | **647** | **13.3%** | **2.61** | **68.5** |
| test | 150 | 9 | 1267 | 34.7% | 4.14 | 76.4 |

Consecuencias:

- Val es más difícil (cicatrices pequeñas, menos prevalencia) y su línea base de
  AUC-PR es más baja. Las métricas de val y de test **no se comparan entre sí**, solo
  corridas contra corridas sobre el mismo conjunto.
- Seleccionar por val favorece a los modelos que ven bien las cicatrices pequeñas.
  Eso es deseable, pero hay que decirlo en el documento.
- Con 10 zonas, y 3 de ellas con el 64% del quemado, val es ruidoso: una diferencia
  menor a 0.01 en val AUC-PR no basta para decidir. Si dos corridas quedan así de
  cerca, se corre una segunda semilla de ambas.
- El umbral calibrado en val (menor prevalencia) tiende a quedar algo más alto de lo
  que le convendría a test. Es un sesgo conservador y se acepta: elegirlo en test
  sería peor.

## Paso 1 — Umbral calibrado en val sobre lo ya entrenado (minutos)

`metrics.umbral_optimo()` busca en el histograma de probabilidades (el mismo del
AUC-PR) el umbral que maximiza el IoU. `train.py` lo hace solo al final de cada
corrida. Para las corridas de la ronda 1, que no lo tienen:

```python
!python calibrar_umbral.py --grid-root /content/runs_grid \
    --data-root /content/dataset_teselado_balanceado --amp
```

`--data-root` tiene que ser **el mismo dataset con el que se entrenó**: su
`stats.json` define la normalización. Imprime IoU y F1 de val a 0.5 y al umbral
calibrado, y escribe `umbral_val`, `val_umbral_val` y `test_umbral_val` en cada
`resumen.json`. `predecir.py` toma ese umbral por defecto (lo puedes pisar con `--umbral`).

## Paso 2 — Balanceado contra original (1 corrida, ~80 min)

`comparativo_1.csv` (original) no tiene métricas de val, así que no sirve para
decidir. Se corre C1 sobre el dataset original con las mismas condiciones que la
ronda 1, en otra carpeta:

```python
!python grid_search.py --data-root /content/dataset_teselado \
    --out-root /content/runs_grid_original \
    --mirror-dir /content/drive/MyDrive/incendios_forestales/runs_grid_original \
    --only unet --configs C1
```

Hay que recalcular antes el `stats.json` del dataset original si se borró. Gana el
dataset con mayor `val_auc_pr` (comparar con C1 balanceado = **0.424**). Si la
diferencia es < 0.01, se corre `--semilla 7` en ambos.

## Paso 3 — Ronda 2 (`--ronda 2`, 4 corridas sobre el dataset ganador)

Hiperparámetros de C1. Toda la ronda usa **100 épocas, paciencia 15 y selección del
epoch por AUC-PR de val** (`--seleccion auc_pr`), así el criterio dentro de cada
corrida es el mismo con el que se comparan las corridas.

| id | qué cambia respecto a G1 | flag de train.py |
|---|---|---|
| G1 | base de la ronda (C1 + 100 ép. + selección por AUC-PR) | — |
| G2 | Lovász-hinge + BCE: optimiza el IoU directamente | `--loss lovasz` |
| G3 | focal + Dice calculado sobre el lote | `--loss focaldice --dice-modo lote` |
| G4 | muestreo ponderado por estrato de hectáreas | `--muestreo ponderado` |

```python
!python grid_search.py --ronda 2 --data-root /content/dataset_teselado \
    --out-root /content/runs_grid_r2 \
    --mirror-dir /content/drive/MyDrive/incendios_forestales/runs_grid_r2 --only unet
```

En la ronda 2, epochs y patience van fijados en cada config y pisan los de la CLI. A
~1.56 min/época, 4 corridas de hasta 100 épocas son ~6–10 h: conviene partirlas en
dos sesiones con `--configs G1,G2` y `--configs G3,G4`.

Detalles de cada eje:

- **Lovász (G2)**: Berman et al. 2018, implementado en torch puro en `train.py`
  (`lovasz_hinge`), por imagen. `--w-dice` pesa el término de región (aquí Lovász) y
  la BCE recibe `1 - w_dice`.
- **Focal + Dice por lote (G3)**: la focal (γ=2, sin α) baja el peso del fondo fácil.
  El Dice original se calcula por tesela con +1 de suavizado, así que una tesela con 3
  píxeles quemados pesa igual que una con 3000. Por lote, cada tesela pesa según sus
  píxeles.
- **Muestreo ponderado (G4)**: `WeightedRandomSampler` en `dataset.py`. Las teselas
  de train se reparten en tres estratos de hectáreas quemadas (< 10 negativas,
  10–80 cicatriz pequeña, ≥ 80 cicatriz grande) y cada estrato se sortea con la misma
  frecuencia. A diferencia de `balancear_dataset.py`, no se descarta ninguna tesela
  real ni se fabrican copias. Necesita `inventario_teselas.csv` en el `--data-root`
  (o `--inventario`) con los nombres del dataset **original**: no corre sobre el
  balanceado, que tiene copias `_gN` que no están en el inventario.
  (Una variante de `balancear_dataset.py` que conservara todas las positivas y solo
  las negativas reales daría exactamente el dataset original, por eso no se añadió.)

## Paso 4 — Cierre

El ganador por val AUC-PR se re-entrena con paciencia larga, y el mismo protocolo
(dataset, pérdida, selección y umbral de val) se aplica a DeepLab (`--ronda 2 --only
deeplab`) y a SegFormer (su ronda 2 se define cuando termine su ronda 1). **Recién
entonces** se lee el test de cada modelo final, a 0.5 y al umbral de val
(`test_umbral_val`), y se reporta tal cual salga.

## Columnas nuevas de `grid_resultados.csv`

Al final, para no mover las de la ronda 1: `loss, dice_modo, seleccion, muestreo,
umbral_val, val_iou_umbral, val_f1_umbral, test_iou_umbral, test_f1_umbral`. Las
corridas de la ronda 1 las traen vacías hasta que se les pasa `calibrar_umbral.py`.

---

# Corridas finales: G3 × 3 semillas × 3 modelos

Resultado de la ronda 2 (U-Net, dataset original, val AUC-PR): **G3 0.489** > G1 0.466 >
G4 0.458 > G2 0.250 (Lovász colapsó en el epoch 2). Con eso queda fijado el protocolo
final: dataset original, focal + Dice por lote, 100 épocas, paciencia 15, epoch elegido
por val AUC-PR y umbral calibrado en val.

Ese protocolo se corre **idéntico** para U-Net, DeepLabV3+ y SegFormer (mismas configs
en `GRUPOS_POR_RONDA[2]`, solo cambia `--model`), con tres semillas:

| config | semilla |
|---|---|
| `G3` | 42 |
| `G3_s7` | 7 |
| `G3_s123` | 123 |

`G3_s7` y `G3_s123` son G3 con otra semilla y nada más: la semilla va en la config y pisa
la de la CLI (`prueba_sintetica.py` lo verifica). La semilla mueve la inicialización, el
orden de las teselas y los giros de la augmentation. Con tres se reporta media ±
desviación, y una diferencia entre modelos solo se afirma si supera esa variación.

```python
!python grid_search.py --ronda 2 --data-root /content/dataset_teselado \
    --out-root /content/runs_grid_r2 --mirror-dir .../runs_grid_r2 \
    --only deeplab --configs G3,G3_s7,G3_s123
```

`unet/G3` ya existe en `runs_grid_r2` y se reutiliza. Son 8 corridas nuevas, ~14 h de T4
en total, una sesión por modelo.

**Selección y reporte** (notebook, 13.4):

1. Mejor modelo: el de mayor val AUC-PR **medio** entre semillas.
2. Corrida para exportar predicciones (secciones 14–15): de cada modelo, su semilla con
   mejor val AUC-PR.
3. El test se lee una vez y se reporta como media ± desviación, a 0.5 y al umbral de val.
   Se reportan todas las semillas, nunca "la mejor semilla".

**Limitación a declarar:** la configuración común se ajustó con U-Net, así que podría
favorecerlo frente a SegFormer, que en la ronda 1 tenía un grupo propio con warmup que
no llegó a correrse. Es el costo del principio de equidad (misma configuración para
todos) y conviene decirlo en la metodología.
