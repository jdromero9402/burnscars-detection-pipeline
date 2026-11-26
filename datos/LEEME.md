# Datos

```
crudos/        descargas sin tocar (versionadas)
intermedios/   FIRMS a medio procesar (no versionado: se regenera)
procesados/    oficiales limpios, eventos del clustering e imágenes del dataset
```

## Fuentes de `crudos/`

| Archivo | Fuente | Cobertura | Licencia / uso |
|---|---|---|---|
| `firms/<depto>/modis.csv` | NASA FIRMS, archivo MODIS C6.1 (MCD14ML), Terra y Aqua. [firms.modaps.eosdis.nasa.gov/download](https://firms.modaps.eosdis.nasa.gov/download/) | 2015-01-01 a 2025-12-31, *bounding box* del departamento | Datos abiertos de NASA. Se cita como se indica abajo |
| `firms/<depto>/viirs.csv` | NASA FIRMS, archivo VIIRS S-NPP 375 m (VNP14IMG, colección 2) | igual | igual |
| `ideam/consolidado_2015_2024.csv` | IDEAM, consolidado nacional de incendios de la cobertura vegetal | 2015–2024 | [Link de descarga](https://drive.google.com/file/d/1AuO-JAJQC_IEL_zaYAmA0S60HSt5j0K6/view?usp=sharing), descargado en septiembre del 2026 |
| `ungrd/consolidado_2015_2025.csv` | UNGRD, consolidado de emergencias, solo incendios forestales y de cobertura vegetal | 2015–2025 | [Link de descarga](https://drive.google.com/file/d/1yFpM1rPqk7RudC7eq2Sb6phiACKJwP-s/view?usp=sharing), descargado en septiembre del 2026 |
| `divipola.csv` | DANE, codificación DIVIPOLA de municipios | — | [Descargar](https://www.datos.gov.co/d/gdxc-w37w), Descargado el 08 de agosto del 2026 |
| `municipios_shapefile/col_admbnda_adm2_mgn_20200416.*` | OCHA / HDX, *Colombia – Subnational Administrative Boundaries* (COD-AB, a partir del MGN del DANE), publicado el 2020-04-16. [data.humdata.org/dataset/cod-ab-col](https://data.humdata.org/dataset/cod-ab-col) | Colombia, nivel municipal | Términos de uso de HDX (ver la página del conjunto) |

Cita de FIRMS que pide la NASA: *We acknowledge the use of data and/or imagery
from NASA's Fire Information for Resource Management System (FIRMS)
(https://earthdata.nasa.gov/firms), part of NASA's Earth Science Data and
Information System (ESDIS).*

Las imágenes del dataset salen de HLS (Harmonized Landsat Sentinel-2, NASA LP DAAC,
colecciones `NASA/HLS/HLSL30/v002` y `NASA/HLS/HLSS30/v002` en Google Earth Engine).
No están en el repo: se bajan de [Zenodo](https://doi.org/10.5281/zenodo.24594598) o se regeneran con
`codigo/3_gee/exportar_dataset_dnbr.py` (ver el README).

## Regenerar `intermedios/`

```bash
python codigo/2_firms/1_asignar_municipio.py vichada
python codigo/2_firms/1_asignar_municipio.py valle
python codigo/2_firms/2_depurar_hotspots.py            # los dos departamentos
python codigo/2_firms/3_separar_dentro_fuera_depto.py  # los dos departamentos
```

Lo que cambia entre etapas es la carpeta, no el nombre del archivo:
`crudos/firms/vichada/modis.csv` → `intermedios/firms/vichada/con_municipio/modis.csv`
→ `.../depurado/modis.csv` → `.../dentro_depto/modis.csv`.

## `procesados/`

- `oficiales_limpios/{ideam,ungrd}.csv`: salida de `codigo/1_fuentes_oficiales/limpiar_*.py`.
- `eventos/<eps_km>_<eps_dias>_<min_samples>/<depto>/eventos.csv`: un registro por
  evento del ST-DBSCAN. La combinación usada en la tesis es `5.0_3.0_3`; las demás son
  del barrido de parámetros. `hotspots_evento.csv` (los hotspots con su `evento_id`) no
  se versiona porque pesa ~56 MB y se regenera con `4_agrupar_eventos.py`.
- `eventos/5.0_3.0_3/valle/cobertura_eventos.csv`: estrato de cobertura (WorldCover)
  de los eventos del Valle, para la prueba de transferencia.
- `imagenes_eventos/`: imágenes POST, máscaras dNBR y teselas. No se versiona ([Zenodo](https://doi.org/10.5281/zenodo.24594598)).

## Problemas conocidos de los datos

- **UNGRD 2025.** Los registros de enero a abril de 2025 traen códigos DIVIPOLA
  inválidos (99xxx). Son los 134 municipio-mes que la concordancia marca como
  `solo_oficial`.
- **Log de exportación.** `resultados/logs_descarga/descarga_imagenes_1000_30m.csv` tiene
  una línea mal formada (`evento_10008`, termina en `0.999Si,`). El campo `procesado` es
  correcto; `exportar_dataset_dnbr.ids_exportados()` la lee bien.
- **Valle del Cauca.** Con ≥ 20 detecciones por evento solo quedaban 4 eventos, por eso
  el dataset de entrenamiento es solo de Vichada. El Valle se usa como prueba de
  transferencia, con la regla bajada a ≥ 5 detecciones.
