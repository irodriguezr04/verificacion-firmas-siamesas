# Verificación de firmas manuscritas con redes siamesas

Proyecto final de **Aprendizaje Automático y Profundo** · Máster en Ingeniería Informática · Universidad de Extremadura (curso 2026/2027).

**Autor:** Ismael Rodríguez Rico

Dadas una **firma de referencia** y una **firma dudosa**, el modelo decide si las ha hecho la misma persona o si la dudosa es una **falsificación**. Funciona con personas que la red **no ha visto nunca** durante el entrenamiento, sin necesidad de reentrenar.

## Resultados principales

Evaluación sobre el conjunto de test: **8 personas nunca vistas** y 4.416 pares de firmas. El umbral de decisión se fija en validación y se aplica sin cambios en test.

| Modelo | EER | AUC | FAR | FRR | Exactitud |
|---|---|---|---|---|---|
| Línea base (distancia entre píxeles) | 48,5 % | 0,52 | 89,7 % | 13,8 % | 48,3 % |
| **Siamesa CNN desde cero** | **18,0 %** | **0,91** | **17,6 %** | **18,3 %** | **82,1 %** |
| Siamesa MobileNetV2 (fine-tuning) | 24,3 % | 0,83 | 36,1 % | 15,1 % | 74,4 % |
| Siamesa MobileNetV2 (congelada) | 24,6 % | 0,83 | 28,9 % | 20,6 % | 75,2 % |

- **FAR:** porcentaje de falsificaciones aceptadas (el error grave: fraude).
- **FRR:** porcentaje de firmas auténticas rechazadas.
- **EER:** punto en el que FAR = FRR; es la métrica principal en verificación de firmas (cuanto más baja, mejor).
- **AUC:** área bajo la curva ROC (1 = perfecto, 0,5 = azar).

**Mejora sin reentrenar: varias firmas de referencia.** Comparando la firma dudosa con *k* firmas auténticas de la persona y usando la distancia media (protocolo distinto al de la tabla anterior):

| Referencias (k) | EER validación | EER test | AUC test | FAR | FRR |
|---|---|---|---|---|---|
| 1 | 25,6 % | 17,1 % | 0,919 | 21,9 % | 8,6 % |
| 3 | 22,0 % | 13,9 % | 0,936 | 16,1 % | 11,8 % |
| **5 (elegida en validación)** | **18,9 %** | **16,0 %** | **0,925** | **10,9 %** | **22,4 %** |

Con 5 referencias, las falsificaciones aceptadas bajan a la mitad (del 21,9 % al 10,9 %).

![Curvas ROC en test](resultados/04_roc_y_distancias.png)

## Problema y elección de la arquitectura

| Enfoque | Pregunta que responde | ¿Persona nueva? | Problema |
|---|---|---|---|
| Comparar píxeles | ¿Se parecen las imágenes? | Sí | Nadie firma dos veces igual: no funciona |
| CNN clasificadora | ¿De quién es esta firma? | No: hay que reentrenar | Necesita muchas firmas de cada persona |
| **Red siamesa** | **¿Son de la misma persona?** | **Sí, sin reentrenar** | Aprende una medida de similitud |

Una red siamesa aprende a **comparar**, no a reconocer a personas concretas. Por eso funciona con personas nuevas y con pocas firmas de cada una.

## Dataset

**CEDAR** (Center of Excellence for Document Analysis and Recognition, Universidad de Buffalo). Se usó la copia pública de Kaggle [CEDAR-Dataset](https://www.kaggle.com/search?q=CEDAR-Dataset).

- 55 personas × (24 firmas auténticas + 24 falsificaciones hábiles) = **2.640 imágenes**, clases equilibradas.
- Imágenes de tamaño variable: de 264 a 882 píxeles de ancho y de 156 a 696 de alto.
- **Calidad de los datos:** las auténticas están escaneadas sobre papel gris y las falsificaciones sobre fondo blanco. El preprocesado elimina el fondo para que la red no aprenda ese atajo.

El dataset **no se incluye en este repositorio**: hay que añadirlo desde Kaggle (ver *Reproducir los resultados*).

### División por personas (*writer-independent*)

| Conjunto | Personas | Pares |
|---|---|---|
| Entrenamiento | 40 | 6.000 pares nuevos al azar en cada época (50 % positivos) |
| Validación | 7 | 3.864 pares fijos y equilibrados |
| Test | 8 | 4.416 pares fijos y equilibrados |

La división se hace **por personas, no por imágenes**, con semilla fija; queda guardada en [`resultados/division_personas.json`](resultados/division_personas.json).

- **Par positivo (1):** dos firmas auténticas de la misma persona.
- **Par negativo (0):** una auténtica y una falsificación de esa misma persona.

### Preprocesado

1. Escala de grises.
2. Inversión (tinta con valores altos, fondo a 0).
3. Eliminación del fondo con el umbral de Otsu.
4. Recorte al rectángulo que contiene la tinta.
5. Redimensionado a 128 × 256 conservando la proporción (relleno negro).
6. Normalización a [0, 1].

**Aumento de datos** (solo en entrenamiento): giro de ±5°, desplazamiento del 5 % y escala de 0,9 a 1,1.

![Preprocesado](resultados/02_preprocesado.png)

## Arquitectura

Dos ramas idénticas con **pesos compartidos**. Cada firma se convierte en un vector (*embedding*) de 128 valores normalizado a longitud 1; si la distancia euclídea entre los dos vectores es menor que el umbral, la firma se acepta como auténtica.

```
Firma de referencia ─► Rama CNN ─► e₁ (128) ─┐
                                              ├─► d = ‖e₁ − e₂‖ ─► d < umbral ? auténtica : falsificación
Firma dudosa ───────► Rama CNN ─► e₂ (128) ─┘
                   (mismos pesos)
```

**Rama CNN desde cero** (421.216 parámetros), entrada 1 × 128 × 256:

| Bloque | Capas | Salida |
|---|---|---|
| 1 | Conv 3×3 (32) + BatchNorm + ReLU + MaxPool 2×2 | 32 × 64 × 128 |
| 2 | Conv 3×3 (64) + BatchNorm + ReLU + MaxPool 2×2 | 64 × 32 × 64 |
| 3 | Conv 3×3 (128) + BatchNorm + ReLU + MaxPool 2×2 | 128 × 16 × 32 |
| 4 | Conv 3×3 (256) + BatchNorm + ReLU + MaxPool 2×2 | 256 × 8 × 16 |
| Cabeza | Global Average Pooling + Dropout 0,3 + Linear 256 → 128 + normalización L2 | 128 |

**Ramas MobileNetV2** (preentrenada en ImageNet): se sustituye su clasificador por Linear 1280 → 128. La firma en gris se replica en 3 canales y se normaliza como ImageNet.

- *Fine-tuning:* se entrenan todas las capas (2.387.840 parámetros).
- *Congelada:* solo se entrena la cabeza (163.968 parámetros).

### Función de pérdida

*Contrastive loss* (Hadsell, Chopra y LeCun, 2006), con *d* la distancia y *m* = 1 el margen:

L = y · d² + (1 − y) · máx(0, m − d)²

Acerca los pares de la misma persona y aleja los pares con falsificación hasta, al menos, el margen.

## Entrenamiento

| Hiperparámetro | Valor | Justificación |
|---|---|---|
| Optimizador | Adam | Converge rápido y es robusto sin mucho ajuste |
| Tasa de aprendizaje | 10⁻³ (CNN y cabezas) · 10⁻⁴ (capas preentrenadas) | Más baja en lo preentrenado para no destruirlo |
| Tamaño del lote | 64 pares | Gradientes estables; cabe en una GPU T4 |
| Datos por época | 6.000 pares nuevos al azar | Más variedad con solo 40 personas |
| Épocas | Máximo 30, *early stopping* con paciencia 5 | Se guarda el modelo con mejor EER de validación |
| Regularización | Dropout 0,3, BatchNorm, aumento de datos | Pocas personas: riesgo de memorizar |
| Inicialización | Kaiming uniforme (por defecto en PyTorch) · ImageNet en MobileNetV2 | |
| Semilla | 42 | Reproducibilidad |

![Curvas de entrenamiento](resultados/03_curvas_entrenamiento.png)

## Análisis crítico

- **Comparar píxeles equivale al azar** (AUC 0,52): la red aprende una similitud real.
- **Más grande no es mejor.** MobileNetV2 con *fine-tuning* se sobreajusta desde la primera época (pérdida de entrenamiento de 0,158 a 0,009 mientras la de validación sube). Congelada no se sobreajusta, pero se estanca en un 24 % de EER: las características de ImageNet (fotos) no capturan bien los trazos de tinta. El problema principal es el **dominio**, no solo el tamaño.
- **El error depende mucho de la persona:** el EER va del 4,0 % (persona 3) al 25,4 % (persona 34).
- **Errores:** las falsificaciones aceptadas son imitaciones casi perfectas; las auténticas rechazadas se comparan todas con una misma referencia atípica de la persona 34. Esto motivó la mejora con varias referencias.

![Análisis de errores](resultados/05_analisis_errores.png)

### Limitaciones

- Solo 55 personas, y 7 en validación: las estimaciones son ruidosas (el EER de validación de la CNN oscila entre el 20 y el 27 %).
- Un único dataset escaneado: con fotos de móvil cambia el dominio.
- Un umbral único para todas las personas.

### Líneas futuras

- Más datos y otros datasets públicos de firmas (por ejemplo, BHSig260).
- *Triplet loss* con selección de tríos difíciles.
- Umbral adaptado a cada persona.
- *Fine-tuning* parcial (descongelar solo los últimos bloques de MobileNetV2).
- Mayor resolución y firmas en tableta (presión, velocidad).

## Estructura del repositorio

```
├── README.md
├── requirements.txt
├── notebooks/
│   ├── Siamesa_Firmas_CEDAR.ipynb   # Proyecto completo: datos, 3 modelos, entrenamiento, evaluación y análisis
│   └── Demo_Firmas.ipynb            # Demo: carga el modelo entrenado y verifica pares de firmas
└── resultados/
    ├── 01–06_*.png                  # Figuras (ejemplos, preprocesado, curvas, ROC, errores, varias referencias)
    ├── resultados_test.json / .csv  # Métricas en test de los 4 modelos
    ├── resultados_multireferencia.json
    ├── historial_*.json             # Pérdida y EER por época de cada modelo
    ├── division_personas.json       # Qué personas van a entrenamiento, validación y test
    └── mejor_*.pt                   # Pesos del mejor modelo de cada tipo
```

## Reproducir los resultados

### Opción recomendada: Kaggle (gratis, con GPU)

1. Crea un notebook en [Kaggle](https://www.kaggle.com) e importa `notebooks/Siamesa_Firmas_CEDAR.ipynb` (*File → Import Notebook*).
2. Añade el dataset **CEDAR-Dataset** (*Add Input*). El código localiza las imágenes `original_*` y `forgeries_*` en cualquier subcarpeta de `/kaggle/input`.
3. En *Session options*: **GPU T4** e **Internet activado** (para descargar los pesos de MobileNetV2).
4. *Run All*. Tarda unos **32 minutos** en una GPU T4. Los resultados se guardan en `/kaggle/working/resultados` y en `resultados.zip`.

### En local

```bash
python -m venv entorno
entorno\Scripts\activate          # Windows  (Linux/Mac: source entorno/bin/activate)
pip install -r requirements.txt jupyter
set DATA_ROOT=C:\ruta\a\CEDAR     # Linux/Mac: export DATA_ROOT=/ruta/a/CEDAR
set SALIDA=resultados_local
jupyter notebook notebooks/Siamesa_Firmas_CEDAR.ipynb
```

Sin GPU funciona, pero el entrenamiento es mucho más lento. Las variables `EPOCAS`, `BATCH` y `PARES_POR_EPOCA` también se pueden cambiar como variables de entorno para pruebas rápidas.

### Demo sin reentrenar

`notebooks/Demo_Firmas.ipynb` carga `mejor_CNN_desde_cero.pt` y compara firmas en segundos. En Kaggle, añade como entradas el dataset CEDAR y la salida del notebook de entrenamiento (o sube la carpeta `resultados/` de este repositorio como dataset), y ejecuta las celdas en orden. Con la persona 2 de test:

| Comparación | Distancia | Veredicto (umbral 0,336) |
|---|---|---|
| Auténtica 1 frente a auténtica 6 | 0,104 | Auténtica |
| Auténtica 1 frente a falsificación 4 | 0,680 | Falsificación |

**Entorno probado:** Kaggle, Python 3.13, PyTorch 2.11, torchvision 0.26, GPU NVIDIA T4.

## Referencias

- R. Hadsell, S. Chopra y Y. LeCun (2006). *Dimensionality Reduction by Learning an Invariant Mapping*. CVPR.
- F. Schroff, D. Kalenichenko y J. Philbin (2015). *FaceNet: A Unified Embedding for Face Recognition and Clustering*. CVPR.
- M. Sandler, A. Howard, M. Zhu, A. Zhmoginov y L.-C. Chen (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. CVPR.
- M. K. Kalera, S. Srihari y A. Xu (2004). *Offline Signature Verification and Identification Using Distance Statistics*. International Journal of Pattern Recognition and Artificial Intelligence (dataset CEDAR).
