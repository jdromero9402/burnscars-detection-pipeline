# Modelos fundacionales (Prithvi-EO-2.0 y Clay v1.5): configuración y diseño de experimentos

> Bitácora de trabajo, escrita mientras se corrían los experimentos. Las cifras
> finales están en `resultados/metricas_modelos/` y en el README.

Estado:
- Pasos 1–2 implementados.
- El 14 oct 2026 el entrenamiento se alineó con el protocolo de los tradicionales (sección
  *Protocolo alineado*). Esto **reemplaza** la vía YAML/LightningCLI del Paso 2 para las
  corridas de la tesis.
- El 15 oct 2026 se sumó Clay v1.5 con el encoder congelado (sección *Comparación B*).
- Las corridas en GPU se hicieron entre octubre y noviembre de 2026 (secciones
  siguientes). La vía YAML/LightningCLI (`configs/` y `planificadores.py`) no se
  usó en la tesis y no está en el repo público.

## Datos (Paso 1)

Prithvi usa **las mismas teselas** que los modelos tradicionales:
`event_images_30m_20_4km/dataset_teselado/`, generado por `teselar_dataset.py`.
Esto implica el mismo split por zona (rejilla de 0.5°, semilla 42) y el mismo test.
No se volvió a teselar.

`codigo/5_modelos/prithvi/preparar_splits_prithvi.py` valida las teselas y escribe
`splits/{train,val,test}.txt` y `teselas_prithvi.csv`. Resultado (6 oct 2026):

| split | teselas | eventos | % px quemados | 0 | (0,1 %] | (1,10 %] | (10,50 %] | (50,100 %] |
|---|---|---|---|---|---|---|---|---|
| train | 6293 | 700 | 4,640 | 340 | 2323 | 2738 | 876 | 16 |
| val | 1349 | 150 | 2,607 | 116 | 630 | 515 | 87 | 1 |
| test | 1349 | 150 | 4,139 | 106 | 475 | 604 | 161 | 3 |

Hay 0 teselas inválidas, y los conteos coinciden con `tiling_reporte.csv`.
El 4,6 % de píxeles quemados indica un desbalance fuerte, por lo que se usa focal loss.

**Verificado:** las teselas tienen 7 bandas float32 en reflectancia de 0 a 1
(`coastal, blue, green, red, nir, swir1, swir2`), armonizadas L30/S30 en GEE.

### Limitaciones documentadas
- **Sin ignore_index.** Los píxeles con nube o nodata se imputaron con la media
  de la tesela y cuentan como "no quemado" en los 4 modelos por igual.
  Las teselas con más de 30 % de NaN se descartaron al teselar.
- **Sin análisis por sensor.** La imagen POST es la mediana de L30 y S30 combinadas.
- **Recorte arriba-izquierda**, no centrado. Se pierden entre 10 y 11 px de borde.

## Protocolo alineado con los tradicionales (14 oct 2026)

Archivos (en `codigo/5_modelos/prithvi/`):
- `train_gfm.py` (antes `train_prithvi.py`), con `--modelo prithvi|clay`;
- `modelo_prithvi.py` y `modelo_clay.py`;
- `prithvi_finetuning.ipynb` (Colab).

`train_gfm.py` importa de `train.py` la pérdida, `evaluar`, `calibrar_umbral`,
`crear_scheduler` y la regla de selección del epoch. De `grid_search.py` importa la
config `_G3`. Así Prithvi sale del mismo código que U-Net, DeepLabV3+ y SegFormer en
`runs_limpio`.

| | Paso 2 (YAML) | Ahora (igual que G3 con franja) |
|---|---|---|
| Salida | 2 clases, softmax | 1 logit, sigmoide (`num_classes=1`) |
| Pérdida | focal (CE) | focal + Dice por lote, w = 0.5 |
| Selección del epoch | mín. `val/loss`, paciencia 20 | máx. **val AUC-PR**, paciencia 15, máx. 100 épocas |
| Umbral | 0.5 | calibrado en val (máx. IoU) y aplicado a test |
| Métricas | torchmetrics | `metrics.SegMetrics` (histograma, nivel de conjunto) |
| Weight decay | 0.1 (Kaushik) | 1e-4 |
| Batch | 8 | efectivo 16 (16, u 8 × 2 si no cabe en la T4) |
| Augmentación | flips | flips + rot90 (`dataset.py`) |
| Train | completo (6293) | con franja, `--excluir-train` (5418) |
| Semillas | 42 | 42, 7, 123; media ± desviación |
| lr | 1e-4; barrido elegido por `val/loss` | barrido 1e-4 / 5e-5 / 1e-5 elegido por **val AUC-PR** (semilla 42) |

Se mantiene lo que es propio del modelo:
- backbone, necks y UperNet;
- 6 bandas;
- normalización de preentrenamiento;
- warmup de 5 épocas antes del coseno, solo en el fine-tuning completo.

Con micro-lote 8 × 2, el Dice "por lote" se calcula sobre 8 teselas. Es la única
diferencia que queda frente a G3, y la sección 7.2 del notebook la evita si cabe el lote de 16.

Las corridas van a `runs_gfm/<modelo>/` en el Drive, donde también queda un checkpoint de
reanudación cada 5 épocas. La tabla final sale de `tabla_final.py`, que acepta finales por
modelo y corridas ya leídas.

### Barrido de lr del fine-tuning completo (15 oct 2026, semilla 42, solo val)

| config | lr | best_epoch | val AUC-PR | val IoU @umbral | umbral | min |
|---|---|---|---|---|---|---|
| FT_1e-5 | 1e-5 | 34 | **0.5008** | 0.3400 | 0.334 | 45.5 |
| FT_5e-5 | 5e-5 | 27 | 0.4884 | 0.3289 | 0.415 | 36.6 |
| FT_1e-4 | 1e-4 | 39 | 0.4659 | 0.3117 | 0.400 | 46.6 |

- **Tendencia:** a menor lr, mejor. Ganó el extremo del barrido, así que se extendió
  hacia abajo con `FT_5e-6` y, si este gana, `FT_1e-6`. La regla es bajar un paso cada vez
  que gana el lr más bajo probado.
- **Referencia en el mismo val:** U-Net 0.474 ± 0.004, DeepLab 0.450 y SegFormer 0.439
  (`runs_limpio`, 3 semillas). Prithvi `FT_1e-5` queda unos 0.027 arriba, pero con una sola
  semilla.

## Comparación B: GFM congelados, Prithvi frente a Clay (15 oct 2026)

**Objetivo.** Comparar los dos preentrenamientos en igualdad. Por eso los dos van con el
encoder congelado, el mismo decoder (necks [5,11,17,23] → UperNet 256 → cabeza [128,64]
→ 1 logit), las mismas 6 bandas y el protocolo G3 completo. U-Net queda como referencia.

**Por qué congelado.**
- Kaushik et al. (2026) usaron Clay congelado: tenía 26M parámetros entrenables, frente
  a 650M de Prithvi ajustado.
- En su ablación (Tabla V), el fine-tuning completo de Clay solo subió 0.02 de mIoU en el
  mejor lr y colapsó con 1e-3 (mIoU 0.30). Ese lr parece elegido con test.
- Con parche de 8 px, Clay procesa 784 tokens por tesela: no cabe ajustado en una T4.

**Clay v1.5 (`modelo_clay.py`).**
- **Por qué un envoltorio propio.** La fábrica de Clay de TerraTorch 1.1 fija las ondas en 0
  y el GSD en 10, y devuelve el MAE enmascarado. Por eso se usa directamente el `Encoder`
  de v1.5, sin enmascarar, y se toman las salidas de sus 24 bloques.
- **Pesos.** Vienen de HF `made-with-clay/Clay`, `v1.5/clay-v1.5.ckpt` (5.16 GB). Se extrae
  solo `model.encoder.*` (~1.2 GB) y se guarda en el Drive.
- **Metadatos y normalización:**

| | Valor | Fuente |
|---|---|---|
| Encoder | dim 1024, 24 bloques, 16 cabezas, parche 8 | `clay_mae_large` |
| Ondas (µm) | 0.493, 0.56, 0.665, 0.865, 1.61, 2.19 | `sentinel-2-l2a` de `configs/metadata.yaml` |
| Normalización | media/desv. de `sentinel-2-l2a` ÷ 10000 | `metadata.yaml` (la de `landsat-c2l2-sr` está en DN de la Colección 2, no en reflectancia) |
| GSD | 30 m | resolución real de HLS |
| Tiempo y lat/lon | ceros | igual que el ejemplo oficial de segmentación; Prithvi tampoco los recibe |

**Barrido congelado.** Hay uno por modelo, con semilla 42 y decidido por val AUC-PR:
- `CONG_6e-4`: el lr de G3, porque el decoder arranca desde cero;
- `CONG_1e-4`;
- `CONG_1e-5`: el lr de Kaushik et al. para Clay; se corre solo si gana `CONG_1e-4`.

Sin warmup y con micro-lote 16. La ganadora de cada modelo se repite con las semillas
7 y 123. En las tablas, Prithvi congelado aparece como `prithvi_cong`.

**Comparaciones por pares** (sección 13 del notebook):

| Par | Qué responde |
|---|---|
| Prithvi completo − U-Net | comparación A |
| Clay − Prithvi congelado | comparación B |
| Clay − U-Net | ¿un GFM sin ajustar el encoder alcanza a U-Net? |
| Prithvi completo − Prithvi congelado | ¿cuánto aporta ajustar el encoder? |

**Limitaciones.**
- La pirámide de Clay sale a 112/56/28/14 px y la de Prithvi a 56/28/14/7, porque el
  parche es distinto. Es inherente a cada encoder.
- Las ondas y la normalización son las de Sentinel-2. HLS mezcla L30 y S30, pero las
  bandas están armonizadas.

## Configuración (Paso 2)

> Reemplazada para las corridas de la tesis por el protocolo alineado (arriba). Se conserva como
> referencia de la configuración TerraTorch. La arquitectura sigue igual.

Los archivos están en `codigo/5_modelos/prithvi/configs/`: la base y dos overlays.

```bash
export PYTHONPATH=$PYTHONPATH:/content/<repo>/codigo/5_modelos/prithvi
terratorch fit  --config prithvi300tl_base.yaml --config prithvi300tl_frozen.yaml
terratorch fit  --config prithvi300tl_base.yaml --config prithvi300tl_full.yaml \
    --optimizer.init_args.lr 5.e-5 --trainer.logger.init_args.name prithvi300tl_full_lr5e-5
terratorch test --config ... --ckpt_path <best.ckpt>
```

### Procedencia de cada decisión

| Decisión | Valor | Fuente |
|---|---|---|
| Backbone | `prithvi_eo_v2_300_tl`, 6 bandas B02–B07, 224 px, parche 16 | Prithvi (HF config.json) |
| Necks | SelectIndices [5,11,17,23] → ReshapeTokensToImage → LearnedInterpolateToPyramidal | Prithvi/IBM (burn_scars_config.yaml) |
| Decoder | UperNet, canales 256, head [128,64], dropout 0.1 | **Kaushik** (código) |
| Pérdida | focal | **Kaushik** (código) |
| Optimizador | AdamW, lr 1e-4, weight decay 0.1 | **Kaushik** (código) |
| Augmentación | flip horizontal | **Kaushik** (código) |
| Augmentación | flip vertical | adaptación |
| Scheduler | coseno con warm-up de 5 épocas | **adaptación** (Kaushik usa StepLR 10/0.9) |
| Early stopping | paciencia 20 sobre `val/loss` | enunciado (no aparece en el código de Kaushik; verificar en el artículo) |
| Semilla | 42 | adaptación (la misma del split) |
| Precisión | 16-mixed | adaptación (la T4 no soporta bf16) |
| Normalización | media y desviación de preentrenamiento ÷ 10000 | Prithvi + adaptación de unidades |
| Escalado del pirámide | LearnedInterpolateToPyramidal con `decoder_scale_modules: false` | adaptación (Kaushik: sin LIP y `scale_modules: true`) |
| Indices | [5,11,17,23] | Kaushik usa [7,15,23,31] porque su backbone es el 600M |

## Diseño de experimentos (Paso 3, planificado)

1. **Principal.** Prithvi completo (el mejor lr del barrido 1e-4 / 5e-5 / 1e-5, elegido
   por val AUC-PR) × 3 semillas frente a U-Net en `runs_limpio`
   (test AUC-PR 0.671 ± 0.011, IoU 0.463 ± 0.010), sobre el mismo test por zona.
   El encoder congelado queda como diagnóstico. (El 0.533 de `comparativo_1.csv` no se reprodujo.)
2. **Few-shot por EVENTOS de train** (diseño final del 22 oct 2026, notebook
   `codigo/5_modelos/fewshot.ipynb`). Reemplaza el plan anterior (k = 1–25 sobre
   `teselas_prithvi.csv`).
   - **Modelos:** U-Net (G3), Prithvi completo (`FT_5e-6`) y Prithvi congelado (`CONG_6e-4`).
   - **Niveles:** k ∈ {10, 25, 50, 100, 250} eventos; "todos" = las corridas finales.
   - **Semillas:** 42, 7 y 123. Son 45 corridas nuevas.
   - **Subconjuntos** (`fewshot_subconjuntos.py`):
     - por evento, sobre el train con franja y solo con eventos con quemado;
     - estratificados por cuartil de tamaño y anidados (k=10 ⊂ … ⊂ 250);
     - iguales para los tres modelos con la misma semilla, así que la comparación es pareada.
   - **Protocolo y configuración:** los de las corridas finales, sin re-ajustar el lr para cada k (limitación).
     Única adaptación: `--pasos-min-epoca 50`, que repite el train sin reemplazo cuando una época tendría menos pasos.
   - **Código:**
     - `dataset.py`, `train.py` y `train_gfm.py` ganan `--incluir-train` y `--pasos-min-epoca`;
       con sus valores por defecto se comportan igual que antes;
     - `fewshot.py` orquesta las corridas (`runs_fewshot/k{k}/…`, con espejo y reanudación);
     - `fewshot_resultados.py` arma la tabla, las diferencias pareadas (t pareada; Welch en "todos"),
       la eficiencia de datos y las figuras.
   - **Lectura:** en test, porque val está sesgado a favor de Prithvi.
   - **Predicciones top** (`fewshot.py --exportar-top 10 --referencia …`): al terminar las 3 semillas de un
     modelo y k, se exportan las 10 mejores y 10 peores teselas de test de la semilla con mejor val AUC-PR.
     También se predicen las teselas de referencia (las mejores y peores de U-Net con todos los datos), para
     comparar una misma tesela entre k y modelos. Salida en `runs_fewshot/_predicciones/k{k}/`. El best.pt de
     Prithvi completo se queda en el Drive solo hasta exportar.
   (Esto mejora una limitación de Kaushik et al., que contaban imágenes y no eventos.)
3. **Zero-shot** (implementado el 10 nov 2026, sección 17 de `prithvi_finetuning.ipynb`).
   Se evalúa `Prithvi-EO-2.0-300M-BurnScars` (IBM/NASA, ajustado con unos 800 recortes de EE. UU.;
   IoU 0.875 en su propio test) sin entrenar con nuestros datos.
   - **Código:** `codigo/5_modelos/prithvi/modelo_burnscars.py` y `zeroshot_burnscars.py`.
   - **Configuración:** la oficial, verificada contra `burn_scars_config.yaml` y `config.json` de HF:
     encoder `prithvi_eo_v2_300` (no TL), los mismos necks, `UNetDecoder` [512, 256, 128, 64],
     2 clases, normalización de su dataset en reflectancia 0–1.
   - **Pesos:** el checkpoint (claves `model.*`) se carga con `strict` y falla si sobra o falta algún peso.
     Su `pos_embed` ya está guardado para 224 × 224.
   - **Salida:** las 2 clases pasan a un logit z₁ − z₀ (misma probabilidad que el softmax; 0.5 = argmax),
     así se mide con `metrics.py` como los demás.
   - **Lecturas:** @0.5 (zero-shot puro) y @umbral de val (adaptación mínima). El AUC-PR no depende del umbral.
   - **Integración:** la corrida `runs_gfm/burnscars/zeroshot/` sirve para `predecir.py`, `analisis_tamano.py`
     y `bootstrap_eventos.py` (pares BurnScars − U-Net y Prithvi FT − BurnScars).
   - No se usa como punto de partida: mezclaría preentrenamiento y etiquetas de incendios de otro país, sería
     injusto con U-Net y su arquitectura es otra.
4. **Métricas.** IoU y F1 de la clase quemada, mIoU, precisión y recall.
   Se recalculan con `metrics.py` (`SegMetrics`) para que todos los modelos
   salgan del mismo código. Además: parámetros entrenables, tiempo por época y
   VRAM pico (`torch.cuda.max_memory_allocated`).

## Cómputo (Paso 4) — Colab T4 de 16 GB

| Modo | Memoria estimada | Batch |
|---|---|---|
| Encoder congelado | ~3–5 GB | 16 (puede subir a 32) |
| Fine-tuning completo | ~10–12 GB (≈4,8 GB entre pesos, gradientes y AdamW fp32; ≈0,6–0,9 GB por muestra de activaciones con AMP) | 8 |

Si da OOM: `--data.init_args.batch_size 4 --trainer.accumulate_grad_batches 2`.
Si aun así no cabe, activation checkpointing.
Estas cifras son estimaciones. Hay que medirlas con una corrida de humo
(`--trainer.fast_dev_run true` y luego 2 épocas con `limit_train_batches`)
antes del barrido.

## Resultados finales y análisis por tamaño (16 oct 2026)

Media ± desv. de 3 semillas (`resultados/metricas_modelos/metricas_fundacionales/`):

| modelo | val AUC-PR | test AUC-PR | test IoU @umbral |
|---|---|---|---|
| Prithvi completo (`FT_5e-6`) | **0.499 ± 0.002** | 0.655 ± 0.006 | 0.456 ± 0.006 |
| Prithvi congelado (`CONG_6e-4`) | 0.483 ± 0.007 | 0.645 ± 0.003 | 0.444 ± 0.002 |
| U-Net | 0.474 ± 0.004 | **0.671 ± 0.011** | **0.463 ± 0.010** |
| Clay congelado (`CONG_6e-4`) | 0.456 ± 0.003 | 0.629 ± 0.004 | 0.433 ± 0.001 |

- **Prithvi completo:** es el mejor por validación (Welch p = 0.003 frente a U-Net), pero en
  test no supera a U-Net (−0.016, p = 0.13).
- **Prithvi congelado frente a Clay congelado:** Prithvi es mejor en todo (p < 0.01).
- **Inversión entre val y test:** los GFM quedan mejor ubicados frente a U-Net en val que en
  test. La hipótesis es que se debe a la composición: val tiene incendios más pequeños.

**Herramientas para comprobarlo:**
- `codigo/5_modelos/cargar_corrida.py` reconstruye cualquier corrida (tradicional o GFM) desde
  su `best.pt`.
- `codigo/5_modelos/analisis_tamano.py` guarda, por tesela, el histograma de probabilidades por
  clase (los mismos 1000 bins de `metrics.py`). Así calcula métricas exactas por estrato en dos
  vistas:
  - por incendio: área quemada del evento, en cuartiles de los eventos de val + test;
  - por tesela: <10, 10–80 y ≥80 ha.

  Da la media ± desv. por modelo y la diferencia con U-Net por estrato, en val y en test. Al
  terminar cada corrida verifica que el conjunto completo reproduce el AUC-PR de `resumen.json`.
- `predecir.py` ahora exporta también Prithvi y Clay (secciones 15 y 16 del notebook). Exporta
  las mejores y peores propias de cada GFM, cada GFM sobre las teselas de U-Net, y U-Net sobre
  las de Prithvi.


## Bootstrap por eventos (30 oct 2026)

`codigo/5_modelos/bootstrap_eventos.py` → `resultados/metricas_modelos/bootstrap/`.

**Método:**
- Remuestrea los 150 eventos de test (y de val) con reposición: 2000 réplicas, pareadas entre modelos.
- Usa los histogramas por tesela de `analisis_tamano.py`.
- Control: sin remuestrear reproduce exactamente el test AUC-PR de las 6 corridas.
- Dos variantes:
  - `media_semillas`: incertidumbre por los datos de test;
  - `semilla_al_azar`: suma también la variación por entrenamiento.

**Test AUC-PR, diferencias con IC 95 %:**

| par | Δ | IC 95 % (media_semillas) | IC 95 % (semilla_al_azar) |
|---|---|---|---|
| Prithvi FT − U-Net | −0.016 | [−0.030, −0.001] | [−0.040, +0.013] |
| Prithvi congelado − U-Net | −0.026 | [−0.039, −0.013] | [−0.047, −0.001] |
| Clay − U-Net | −0.041 | [−0.057, −0.027] | [−0.064, −0.015] |
| DeepLab − U-Net | −0.040 | [−0.049, −0.031] | [−0.064, −0.014] |
| SegFormer − U-Net | −0.044 | [−0.057, −0.031] | [−0.073, −0.014] |
| Clay − Prithvi congelado | −0.016 | [−0.026, −0.005] | [−0.031, +0.000] |
| Prithvi FT − congelado | +0.010 | [−0.003, +0.023] | [−0.008, +0.029] |

En val, Prithvi FT − U-Net = +0.025 [+0.006, +0.048]. La inversión entre val y test es robusta en los dos
sentidos: no es ruido, sino una diferencia real entre las zonas de val y las de test.

## Few-shot: resultados finales (10 nov 2026)

`resultados/metricas_modelos/metricas_fewshot/` (45 corridas + 9 con todos los datos). Test AUC-PR, media ± desv. de 3 semillas:

| eventos | U-Net | Prithvi FT | Prithvi congelado |
|---|---|---|---|
| 10 | 0.473 ± 0.033 | 0.467 ± 0.020 | 0.494 ± 0.039 |
| 25 | 0.544 ± 0.016 | 0.533 ± 0.011 | 0.542 ± 0.019 |
| 50 | 0.573 ± 0.015 | 0.563 ± 0.002 | 0.577 ± 0.011 |
| 100 | 0.585 ± 0.014 | 0.591 ± 0.007 | 0.594 ± 0.010 |
| 250 | 0.632 ± 0.011 | 0.630 ± 0.003 | 0.623 ± 0.005 |
| todos (664) | 0.671 ± 0.011 | 0.655 ± 0.006 | 0.645 ± 0.003 |

- **Prithvi FT ≈ U-Net de 10 a 250 eventos:** las diferencias son ≤ 0.011 y ninguna es significativa. No hay ventaja
  del preentrenamiento con pocos datos.
- **U-Net aprovecha mejor los datos extra:** entre 250 y 664 eventos gana +0.039, frente a +0.025 de FT y +0.022 del
  congelado. Con 250 eventos los GFM ya están en el 96 % de su rendimiento final y U-Net en el 94 %.
- **Congelar o ajustar depende de los datos:** completo − congelado cambia de signo cerca de 100 eventos. Con menos
  conviene congelar; con más, el fine-tuning completo gana.
- **IoU con k=10:** la ventaja de los GFM es de calibración (los umbrales de U-Net son extremos), no de ranking.
- **Limitaciones:** el lr no se re-ajustó para cada k, hay 3 subconjuntos por nivel y no hay bootstrap por eventos.

## Zero-shot BurnScars: resultados (11 nov 2026)

`resultados/metricas_modelos/zeroshot/`. Prithvi-EO-2.0-300M-BurnScars aplicado sin entrenar:

| | val AUC-PR | test AUC-PR | AUC-ROC | test IoU @0.5 | P / R @0.5 | test IoU @umbral val (0.962) |
|---|---|---|---|---|---|---|
| BurnScars (zero-shot) | 0.201 | **0.351** [0.302, 0.401] | 0.892 | 0.230 | 0.25 / 0.75 | 0.278 |
| U-Net (nuestros datos) | 0.474 | 0.671 [0.628, 0.707] | 0.973 | 0.463 | 0.59 / 0.68 | 0.463 |

**Diferencias (bootstrap por eventos, test):**
- BurnScars − U-Net = −0.320 [−0.356, −0.283].
- Prithvi FT − BurnScars = +0.304 [+0.266, +0.341].

Las dos son robustas en las dos variantes.

**Lectura:**
- **Transfiere algo:** su AUC-PR es 8.5 veces la prevalencia, pero la mitad que la de cualquier modelo entrenado con
  nuestras etiquetas, incluidos DeepLab y SegFormer desde cero.
- **En su propio dominio** tenía IoU 0.875; aquí, 0.23.
- **Sobre-segmenta:** marca unas 3 veces el área quemada real (recall 0.75, precisión 0.25), y el umbral calibrado sube
  a 0.96.
- **Hipótesis principal, por verificar en QGIS con las predicciones de 17.3:** las etiquetas no significan lo mismo.
  Nuestras máscaras marcan el *cambio* (dNBR entre PRE y POST de un evento); BurnScars marca *todo lo que se ve quemado*
  en una imagen. Las cicatrices viejas o de quemas recurrentes en la sabana serían "falsos positivos" por definición.

## Ablación: Prithvi TL con fecha y ubicación (implementada el 12 nov 2026, corrida el 13 nov; en el artículo: Tabla XIII)

`codigo/5_modelos/prithvi/prithvi_metadatos.ipynb`, con las corridas en `runs_gfm_meta/` (carpeta aparte).

**Pregunta.** ¿Cambia el desempeño de Prithvi-EO-2.0-300M-TL si recibe lo que lo distingue de la versión base, la fecha y la
ubicación? Las corridas principales no los usan, una limitación señalada en el artículo.

**Diseño.**
- Cambia un solo factor: misma configuración (`FT_5e-6`, `CONG_6e-4`, sin re-ajustar el lr), mismas semillas, mismo
  split con franja y mismo micro-lote.
- Las corridas existentes de `runs_gfm` son el grupo "sin metadatos".
- Etapa 1: Prithvi completo + metadatos (3 corridas). Etapa 2, opcional: congelado + metadatos (3 corridas).

**Metadatos** (`codigo/4_dataset/metadatos_teselas.py`, en local → `metadatos_teselas.csv`):
- **ubicación:** centro de la tesela, desde su transform (EPSG:4326);
- **fecha:** centro de la ventana POST, `fecha_fin + 20` días (la POST es la mediana de `fecha_fin + 1 … + 40`), como año
  y día del año.

**Orden de la ubicación.** (latitud, longitud), según la ficha y el `LocationEncoder` del modelo. El script de inferencia
oficial pasa `lnglat()`; el orden es configurable con `--orden-ubicacion`.

**Implementación.**
- Los 4 valores viajan como canales constantes pegados a la imagen (`DatasetGFM(metadatos=…)`).
- `SegGFMMeta` los separa y los pasa como `temporal_coords` (N, 1, 2) y `location_coords` (N, 2).
- Las codificaciones seno/coseno se calculan en fp32 (`coords_en_fp32`): con AMP, el año ≈ 2023 perdería precisión.
- `cargar_corrida.py` reconstruye estas corridas desde lo que guarda `best.pt`.
- `bootstrap_eventos.py` agrega los pares con/sin metadatos y la figura `bootstrap_metadatos_*`.

**Lectura.** Se decide con val, se reporta test, con diferencias pareadas por semilla y bootstrap por eventos.

### Ablación con metadatos: resultados (13 nov 2026)

`resultados/metricas_modelos/metricas_fundacionales/metadatos/` (etapas 1 y 2, 3 semillas cada una). La celda 7.2 confirmó
que el encoder usa los metadatos: máx. |con − sin| = 0.0011 en la salida inicial.

| | val AUC-PR | test AUC-PR | test IoU @umbral val |
|---|---|---|---|
| Prithvi FT | 0.4991 ± 0.0019 | 0.6551 ± 0.0059 | 0.4555 ± 0.0062 |
| **Prithvi FT + metadatos** | 0.5010 ± 0.0029 | **0.6621 ± 0.0032** | 0.4617 ± 0.0021 |
| Prithvi congelado | 0.4825 ± 0.0066 | 0.6449 ± 0.0030 | 0.4443 ± 0.0023 |
| Prithvi congelado + metadatos | 0.4798 ± 0.0052 | 0.6440 ± 0.0034 | 0.4417 ± 0.0025 |
| U-Net (referencia) | 0.4742 ± 0.0041 | 0.6706 ± 0.0114 | 0.4633 ± 0.0099 |

- **Fine-tuning completo, val:** +0.002 (empate, p = 0.43). Según el protocolo, **no se adopta**.
- **Fine-tuning completo, test:** +0.007; mejoran las 3 semillas (p = 0.048 pareada).
  - Bootstrap, media de semillas: [+0.003, +0.012].
  - Bootstrap, semilla al azar: [−0.005, +0.021], no concluyente.
- **Congelado:** sin efecto en val (−0.003) ni en test (−0.001, IC [−0.007, +0.007]). El beneficio, si existe, requiere
  ajustar el encoder.
- **Frente a U-Net en test, con metadatos:** −0.009 [−0.022, +0.006]. Ya no es significativo (sin metadatos era −0.016
  [−0.030, −0.001]). En val, +0.027 robusto: el mismo sesgo de las zonas de val.
- **Interpretación:** efecto pequeño, coherente con un área de estudio compacta (solo Vichada) y pocas temporadas. La
  ubicación y la fecha varían poco entre teselas.
