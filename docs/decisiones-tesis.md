# Decisiones metodológicas y su justificación

Por qué se tomó cada decisión de diseño del pipeline y de los experimentos.

## Por qué HLS (y no Landsat/Sentinel-2 por separado)

Prithvi-EO-2.0 fue preentrenado con datos HLS. Usar HLS como fuente hace que las
entradas sean compatibles con lo que el modelo fundacional ya "conoce".
Combinar L30+S30 además da revisita de ~2-3 días, clave para hallar escenas
limpias pre/post en zonas nubosas. Cobertura: L30 desde 2013, S30 desde
2015-11-28 (para 2015 y principios de 2016 casi todo será Landsat).

## Por qué la entrada es POST-incendio (no pre, no pre+post)

El modelo debe aprender a reconocer la cicatriz del fuego en la imagen ya
quemada (firma espectral distintiva en SWIR). El dNBR "hace trampa" usando
pre+post para saber la verdad; el modelo debe lograr algo parecido viendo solo
post. Ahí puede brillar Prithvi (su preentrenamiento compensa no ver el antes).
Variante válida: entrada pre+post apilada (más info, comparación distinta). Se
eligió solo-post por ser el planteamiento más revelador para generalización.

## Por qué dNBR como etiqueta y NUNCA como modelo competidor

dNBR define la verdad de terreno. Si se usara también como baseline de detección,
se compararían los modelos contra su propia fuente de etiquetas (circular). Por
eso dNBR es herramienta interna, no objeto de estudio.

## Umbral dNBR

Punto de partida Key & Benson: 0.10 bajo, 0.27 moderado, 0.66 alto. CASI SEGURO
hay que calibrarlo para ecosistemas tropicales del Valle (cañaduzales se
comportan distinto a bosques templados donde se definió). Validar la máscara
contra Google Earth histórico y los cruces oficiales antes de generar el dataset
completo. No generar cientos de máscaras con un umbral sin calibrar.

## Por qué ST-DBSCAN con dos umbrales explícitos (no 3D escalado)

Los datos mezclan km y días (unidades incompatibles). En vez de forzar una
equivalencia artificial (día ≈ X km) para un DBSCAN 3D, se exige que se cumplan
AMBOS umbrales a la vez (vecino si <eps_km Y <eps_dias). Es más interpretable y
defendible: "mismo evento si <2 km y <3 días".

## Encadenamiento de clusters (por qué un evento puede durar más que eps_dias)

DBSCAN aplica el umbral entre puntos vecinos, no entre extremos del cluster. Los
clusters crecen por densidad-conectividad: A(día1)-B(día3)-C(día5)... encadenan
aunque A y el último estén a 15 días. Puede ser correcto (incendio prolongado
real) o fusionar dos incendios cercanos. Para acotar: bajar eps_dias (arriesga
partir incendios reales) o poner tope de duración como post-proceso. Revisar
clusters largos en hotspots_evento.csv para decidir.

## min_samples y el ruido

Bajo (1-2): no pierde incendios pequeños pero cuela falsos positivos (muchos
eventos unitarios dudosos). Alto (3+): filtra falsos positivos pero sacrifica
incendios pequeños reales (van a ruido). Para dataset de etiquetas de calidad,
suele preferirse filtrar falsos positivos. Usar el barrido + validación externa:
si al subir min_samples el ruido crece pero la concordancia con IDEAM/UNGRD se
mantiene, lo descartado probablemente no eran incendios registrados.

## Métricas de clustering (por qué las que se eligieron)

No hay verdad de clusters → no se pueden usar métricas externas puras (ARI/NMI).
Silhouette/Calinski asumen clusters esféricos y penalizan injustamente a DBSCAN
(formas arbitrarias + ruido) y además chocan con las unidades mixtas. Se usan:
(1) métricas descriptivas de estabilidad (interpretables, defendibles) y
(2) validación externa contra IDEAM/UNGRD (validación de dominio, que sí se
tiene). DBCV sería lo teóricamente correcto para densidad pero no es estándar
para el caso espacio-temporal; mencionable como limitación.

## Justificación frente a "¿para qué un modelo si existe FIRMS?"

FIRMS detecta fuego ACTIVO instantáneo como puntos (375m/1km), no área quemada,
y solo mientras arde y el satélite pasa. El modelo delimita el área quemada con
forma y extensión, incluso para incendios que FIRMS no capturó (ardieron entre
pasos o bajo nubes pero dejaron cicatriz). PERO el aporte de la tesis no es
detectar (eso lo hace el dNBR), sino evaluar si el modelo fundacional generaliza
mejor y necesita menos datos que el tradicional. FIRMS/dNBR = herramientas;
modelos = objeto de estudio.

## Validación con IDEAM y UNGRD (roles distintos)

Cruce por CODIGO_MUNICIPIO + mes (no por nombre: evita tildes y variantes tipo
"Guadalajara de Buga"). IDEAM es específico de incendios de cobertura vegetal;
UNGRD es registro de emergencias más amplio (sesgo hacia lo que afecta
población). Discrepancias esperadas y son parte del análisis: solo_firms
(subregistro oficial o falso positivo), solo_oficial (satélite no detectó por
nubes/tamaño/hora de paso). El índice de coincidencia se calcula sobre
municipio-mes CON actividad, no sobre el total (el cuadrante "ninguno" no cuenta).

## Tamaño del dataset (~2000 eventos con umbral 20)

Suficiente para Prithvi (fine-tuning de preentrenado, terreno de pocos datos).
Justo/escaso para U-Net desde cero → usar data augmentation. Esa asimetría no es
defecto: es lo que mide la tesis. El nº real de muestras sale del tiling (cada
evento → varias teselas). Cuidar el desbalance de clases (quemado es minoría):
usar IoU/F1 sobre clase quemado y pérdida tipo Dice/focal.

## Área cuadrada y unidades

Recorte cuadrado (`buffer().bounds()`) para encajar con teselas cuadradas del
tiling posterior (evita bordes enmascarados del círculo). Unidades: 1 ha =
10.000 m² = 100×100 m; 1 km² = 100 ha; ventana 10×10 km = 10.000 ha.

## AlphaEarth (Satellite Embedding dataset) — trabajo futuro, no ahora

Modelo fundacional de Google DeepMind; el producto público son embeddings
precomputados de 64 bandas a 10 m, anuales desde 2017. Problema para este
proyecto: resolución ANUAL choca con el método pre/post (un embedding resume todo
el año, no capta el cambio del incendio), y empieza en 2017 (pierde 2015-16).
Recomendación: mencionar en marco teórico y trabajo futuro, no como componente
central. Los "Custom Satellite Embeddings" (preview) permiten ventanas a medida y
resolverían lo anual; hay programa académico con muestra gratis (fecha de
aplicación pasada: verificar vigencia).
