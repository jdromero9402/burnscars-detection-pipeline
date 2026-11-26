# Detección de áreas quemadas en el Vichada (Colombia)

[![Dataset](https://zenodo.org/badge/DOI/10.5281/zenodo.24594598.svg)](https://doi.org/10.5281/zenodo.24594598)
[![Pesos](https://zenodo.org/badge/DOI/10.5281/zenodo.24566650.svg)](https://doi.org/10.5281/zenodo.24566650)

Código, resultados y pesos de la tesis de maestría que compara modelos de
segmentación tradicionales (U-Net, DeepLabV3+, SegFormer, entrenados desde cero)
con modelos fundacionales geoespaciales (Prithvi-EO-2.0-300M-TL y Clay v1.5) para
detectar áreas quemadas con imágenes satelitales de libre acceso (HLS, 30 m).
Pontificia Universidad Javeriana, 2026.

> **English summary.** Burned-area segmentation in the Vichada savannas (Colombia).
> FIRMS hotspots are clustered into fire events (ST-DBSCAN); for each event, Google
> Earth Engine builds a post-fire HLS composite (7 bands, 30 m) and a dNBR ≥ 0.35
> label. On 1,000 events split by geographic zone, a U-Net trained from scratch
> reaches the best test AUC-PR (0.671 ± 0.011), ahead of fine-tuned Prithvi-EO-2.0
> (0.655 ± 0.006). Code is MIT; the dataset
> ([doi:10.5281/zenodo.24594598](https://doi.org/10.5281/zenodo.24594598)) and the final weights
> ([doi:10.5281/zenodo.24566650](https://doi.org/10.5281/zenodo.24566650)) are on Zenodo.

## Cómo funciona

FIRMS dice **dónde y cuándo** mirar, HLS aporta la **imagen** y el dNBR genera la
**etiqueta**:

1. Los hotspots de FIRMS (MODIS y VIIRS, 2015–2025) se depuran y se agrupan en
   eventos con ST-DBSCAN (5 km, 3 días, 3 detecciones).
2. Para cada evento con 20 o más detecciones, Earth Engine arma el composite HLS
   PRE y POST, calcula el dNBR y exporta la imagen POST (7 bandas) y la máscara
   dNBR ≥ 0.35 en una ventana de 20.4 km.
3. Las imágenes se parten por zona geográfica (700/150/150 eventos) y se teselan
   en 224 × 224 px. Una franja de separación quita de train las teselas que tocan
   val/test en la misma temporada.
4. Los cinco modelos se entrenan con el mismo protocolo (Focal + Dice, selección
   por AUC-PR de validación, 3 semillas, umbral calibrado en val).

El porqué de cada decisión está en [`docs/decisiones-tesis.md`](docs/decisiones-tesis.md).

## Resultados

Test de Vichada, media ± desviación de 3 semillas
(`resultados/metricas_modelos/metricas_fundacionales/corridas_finales_gfm.csv`).
El IoU usa el umbral elegido en validación.

| Modelo | Parámetros (M) | AUC-PR val | AUC-PR test | IoU test |
|---|---|---|---|---|
| U-Net (ResNet-34) | 24.5 | 0.474 ± 0.004 | **0.671 ± 0.011** | **0.463 ± 0.010** |
| Prithvi-EO-2.0 TL, ajuste completo | 319.3 | **0.499 ± 0.002** | 0.655 ± 0.006 | 0.456 ± 0.006 |
| Prithvi-EO-2.0 TL, encoder congelado | 319.3 | 0.482 ± 0.007 | 0.645 ± 0.003 | 0.444 ± 0.002 |
| DeepLabV3+ (ResNet-50) | 26.7 | 0.450 ± 0.006 | 0.631 ± 0.008 | 0.432 ± 0.005 |
| Clay v1.5, encoder congelado | 326.9 | 0.456 ± 0.003 | 0.629 ± 0.004 | 0.433 ± 0.001 |
| SegFormer (MiT-B0) | 3.7 | 0.439 ± 0.007 | 0.627 ± 0.011 | 0.429 ± 0.005 |

La partición de validación tiene incendios más pequeños que la de test, por eso
sus valores son más bajos: no se comparan entre sí. Los análisis complementarios
están en `resultados/metricas_modelos/`:

- `bootstrap/`: intervalos de confianza remuestreando eventos.
- `metricas_fewshot/`: entrenamiento con 10, 25, 50, 100 y 250 eventos.
- `zeroshot/`: Prithvi-EO-2.0 BurnScars (HLS Burn Scars, EE. UU.) sin reentrenar.
- `metricas_fundacionales/metadatos/`: Prithvi con fecha y ubicación.

## Estructura

```
codigo/
  1_fuentes_oficiales/  limpieza y gráficas de IDEAM y UNGRD
  2_firms/              depuración de FIRMS y ST-DBSCAN
  3_gee/                exportación del dataset en Google Earth Engine
  4_dataset/            teselado, inventario, fuga espacial y franja
  5_modelos/            entrenamiento, evaluación e inferencia (Colab)
    prithvi/            Prithvi-EO-2.0 y Clay v1.5 (TerraTorch)
datos/                  fuentes y eventos (ver datos/LEEME.md)
resultados/             métricas, gráficas, concordancia y logs de exportación
docs/                   metodología, Earth Engine y detalle de cada script
```

Las rutas de los scripts locales están ancladas a la raíz del repo, así que se
corren desde cualquier carpeta: `python codigo/2_firms/4_agrupar_eventos.py`.

## Instalación

Etapas 1 a 4 (local, Python 3.14):

```bash
pip install -r requirements.txt
earthengine authenticate                 # una sola vez, para la etapa 3
export EE_PROJECT=<tu-proyecto-de-gcp>   # proyecto de Google Cloud con Earth Engine
```

Etapa 5 (Google Colab con GPU): los notebooks instalan lo que necesitan
(`requirements-colab.txt`). Los modelos fundacionales se entrenaron en una A100 de
40 GB; los tradicionales caben en una T4.

## Datos, dataset y pesos

- **En el repo:** los crudos de FIRMS, IDEAM, UNGRD, DIVIPOLA y el shapefile municipal,
  los eventos del clustering y todos los resultados. Fuentes y licencias en
  [`datos/LEEME.md`](datos/LEEME.md).
- **En Zenodo:**
  - *Dataset* ([doi:10.5281/zenodo.24594598](https://doi.org/10.5281/zenodo.24594598)): las 1,000 imágenes POST y máscaras de Vichada, las teselas de
    train/val/test, `stats.json`, `inventario_teselas.csv`, `excluir_train_franja.csv`
    y `fuga_teselas.csv`.
  - *Pesos* ([doi:10.5281/zenodo.24566650](https://doi.org/10.5281/zenodo.24566650)): las 18 corridas finales (6 modelos × 3 semillas), cada una con
    `best.pt`, `resumen.json` e `history.csv`, más `stats.json`.

Con el dataset de Zenodo se puede saltar la etapa 3, que en Earth Engine tarda días.

## Reproducir el pipeline

### 1. Fuentes oficiales y FIRMS (local)

```bash
python codigo/1_fuentes_oficiales/limpiar_ideam.py
python codigo/1_fuentes_oficiales/limpiar_ungrd.py
python codigo/1_fuentes_oficiales/graficar_oficiales.py

python codigo/2_firms/1_asignar_municipio.py vichada    # spatial join con los municipios
python codigo/2_firms/1_asignar_municipio.py valle
python codigo/2_firms/2_depurar_hotspots.py             # type == 0 y confianza
python codigo/2_firms/3_separar_dentro_fuera_depto.py
python codigo/2_firms/4_agrupar_eventos.py 5.0 3.0 3 vichada   # ST-DBSCAN -> eventos.csv
python codigo/2_firms/4b_barrido_parametros.py barrido         # opcional: barrido de parámetros
python codigo/2_firms/5_validar_concordancia.py                # FIRMS vs IDEAM/UNGRD
```

### 2. Dataset en Earth Engine (local, tareas a Google Drive)

```bash
# Los mismos 1,000 eventos de la tesis (la lista sale del log de exportación):
python codigo/3_gee/exportar_dataset_dnbr.py \
    --eventos-de-log resultados/logs_descarga/descarga_imagenes_1000_30m.csv \
    --log resultados/logs_descarga/reproduccion.csv
```

Las tareas escriben en las carpetas de Drive `images_events_30m` y `masks_events_30m`.
Hay que bajarlas a `datos/procesados/imagenes_eventos/event_images_30m_20_4km/{images,masks}/`.
HLS se reprocesa de vez en cuando, así que los composites pueden no salir idénticos
a los de 2026; el dataset de Zenodo es la versión exacta. Detalles de HLS, Fmask y
cuotas en [`docs/gee.md`](docs/gee.md).

### 3. Teselado, franja y fuga (local)

```bash
python codigo/4_dataset/teselar_dataset.py        # partición por zona y teselas 224 x 224
python codigo/4_dataset/inventario_teselas.py     # una fila por tesela, con su georreferencia
python codigo/4_dataset/clasificar_fuga.py        # val/test limpias o contaminadas
python codigo/4_dataset/franja_separacion.py      # excluir_train_franja.csv
python codigo/4_dataset/metadatos_teselas.py      # fecha y ubicación (ablación de Prithvi)
```

### 4. Modelos (Colab)

Los notebooks esperan una carpeta de Drive (`CARPETA_DRIVE`, por defecto
`MyDrive/incendios_forestales`) con `dataset_teselado.zip`, los CSV de la etapa 3 y
los `.py` de `codigo/5_modelos/` y `codigo/5_modelos/prithvi/` copiados **planos**, en
la misma carpeta. Cada notebook explica sus celdas y qué corre en cada sesión.

| Notebook | Qué reproduce |
|---|---|
| `codigo/5_modelos/benchmark_areas_quemadas.ipynb` | Tradicionales: grid search, ronda 2, corridas finales, fuga, franja (`runs_limpio`) y predicciones |
| `codigo/5_modelos/prithvi/prithvi_finetuning.ipynb` | Prithvi (ajuste completo y congelado) y Clay: barrido de lr, corridas finales, comparaciones por pares, costo, análisis por tamaño, bootstrap y zero-shot BurnScars |
| `codigo/5_modelos/prithvi/prithvi_metadatos.ipynb` | Prithvi con fecha y ubicación |
| `codigo/5_modelos/fewshot.ipynb` | Pocos datos: k = 10 a 250 eventos |
| `codigo/5_modelos/transferencia_valle.ipynb` | Modelos de Vichada evaluados sin reentrenar en el Valle del Cauca |

`codigo/5_modelos/prueba_sintetica.py` es una prueba de humo en CPU con datos
sintéticos. Entradas, salidas y parámetros de cada script en [`docs/scripts.md`](docs/scripts.md).

## Usar los pesos

Baja `pesos_areas_quemadas_vichada.zip` de [Zenodo](https://doi.org/10.5281/zenodo.24566650) y descomprímelo en la raíz
del repo (crea `pesos/`). La entrada es un GeoTIFF con las 7 bandas HLS en el orden
coastal, blue, green, red, nir, swir1, swir2 y reflectancia 0–1, como el que
exporta `exportar_dataset_dnbr.py`:

```bash
pip install torch segmentation-models-pytorch rasterio     # + terratorch==1.1 para Prithvi/Clay
python codigo/5_modelos/inferir.py --run-dir pesos/unet/G3 \
    --imagen evento.tif --salida prediccion.tif
```

La salida trae dos bandas: la probabilidad y la máscara binaria con el umbral
calibrado en validación (`umbral_val` de `resumen.json`).

- **Prithvi:** se descarga de Hugging Face la primera vez.
- **Clay congelado:** `best.pt` no incluye el encoder. Hay que extraerlo una vez de
  `made-with-clay/Clay` (v1.5) con `modelo_clay.preparar_pesos("clay_v15_encoder.pt")`
  y pasarlo con `--pesos-clay`.

Para evaluar sobre las teselas del dataset (métricas, mejores y peores) está
`codigo/5_modelos/predecir.py`.

## Limitaciones del dataset

- Solo Vichada para entrenar. El Valle del Cauca no tenía eventos suficientes y se
  usa solo como prueba de transferencia.
- Se exportaron los 1,000 primeros eventos en orden creciente de duración (de 1 a
  6 días). El 94 % es de diciembre a marzo.
- No hay eventos negativos dedicados. Los negativos son el terreno sin quemar
  dentro de la ventana de 20.4 km de cada evento.
- La etiqueta es el dNBR ≥ 0.35 (severidad moderada-baja de Key y Benson), no
  una delimitación manual.

## Licencia y cita

- Código: [MIT](LICENSE).
- Dataset: CC BY 4.0. Pesos: Apache-2.0 (los de Prithvi derivan de
  Prithvi-EO-2.0, Apache-2.0). Ver los registros de Zenodo.
- Datos de terceros: con la licencia de su fuente (ver `datos/LEEME.md`).

Si usas este trabajo, cítalo como se indica en [`CITATION.cff`](CITATION.cff).
Si usas el dataset o los pesos, cita también su registro de Zenodo.
