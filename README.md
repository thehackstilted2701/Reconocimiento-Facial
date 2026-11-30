# Sistema de Reconocimiento Facial mediante OpenCV y una Red Neuronal Artificial

## Descripción del proyecto

Este sistema implementa un sistema de detección y reconocimiento facial utilizando Python, la librería OpenCV y una Red Neuronal Artificial (ANN).

El sistema permite detectar rostros en tiempo real mediante una cámara web y reconocer identidades presentes en el conjunto de datos Olivetti Faces mediante un modelo de clasificación entrenado con aprendizaje automático.

Ambas funcionalidades se encuentran integradas en un menú principal que también permite consultar los resultados de evaluación.

## Objetivo

Implementar un sistema de reconocimiento facial que combine técnicas de procesamiento de imágenes con una red neuronal artificial para clasificar rostros y evaluar su rendimiento mediante métricas de aprendizaje automático.

## Tecnologías utilizadas

- **Python 3.14.3:** lenguaje de programación.
- **OpenCV 5.1.0:** captura de video, detección facial y visualización de imágenes.
- **YuNet:** modelo de detección de rostros.
- **NumPy:** procesamiento de matrices numéricas.
- **Scikit-learn:** implementación de PCA y MLPClassifier.
- **Matplotlib:** generación de matrices de confusión.
- **Joblib:** almacenamiento y recuperación de modelos entrenados.

Las dependencias completas se encuentran en `requirements.txt`.

## Dataset utilizado

Se utilizó el conjunto de datos **Olivetti Faces**, disponible mediante `sklearn.datasets.fetch_olivetti_faces`.

Sus características son:

- 400 fotografías faciales.
- 40 identidades diferentes.
- 10 fotografías por identidad.
- Resolución original de 64 × 64 píxeles.
- Imágenes en escala de grises.

El conjunto se dividió de manera estratificada:

| Conjunto | Fotografías | Porcentaje |
|---|---:|---:|
| Entrenamiento | 280 | 70% |
| Prueba | 120 | 30% |
| Total | 400 | 100% |

La división se realizó con `random_state=42` para favorecer la reproducibilidad.

## Metodología

### Detección facial

La cámara web captura fotogramas mediante OpenCV. El detector YuNet identifica las regiones correspondientes a rostros y dibuja rectángulos alrededor de ellos.

### Preprocesamiento

Las imágenes se convierten en escala de grises cuando es necesario, se redimensionan a 48 × 48 píxeles y reciben una ecualización de histograma.

Posteriormente, sus píxeles se normalizan al intervalo de 0 a 1 y la imagen se transforma en un vector de 2,304 características.

### Reducción de características

Se utiliza Análisis de Componentes Principales (PCA), configurado con 80 componentes, para reducir la dimensionalidad de los datos antes de la clasificación.

### Red Neuronal Artificial

Se implementó una red neuronal mediante `MLPClassifier` con la siguiente configuración:

- Una capa oculta de 64 neuronas.
- Función de activación ReLU.
- Optimizador L-BFGS.
- Parámetro de regularización `alpha=1.0`.
- Límite de 700 iteraciones.
- Semilla aleatoria 42.

El escalado de características y PCA se ajustan exclusivamente con los datos de entrenamiento mediante un `Pipeline` de scikit-learn.

## Resultados obtenidos

El modelo produjo los siguientes resultados:

| Métrica | Resultado |
|---|---:|
| Exactitud de entrenamiento | 100.00% |
| Exactitud de prueba | 96.67% |
| Fotografías clasificadas correctamente | 116 de 120 |
| Fotografías clasificadas incorrectamente | 4 de 120 |
| F1-score macro | 0.9632 |

Durante el entrenamiento apareció una advertencia de convergencia debido a que el optimizador alcanzó el límite de 700 iteraciones. No obstante, el proceso permitió entrenar y evaluar el modelo.

Los resultados corresponden específicamente al conjunto de prueba de Olivetti Faces y no representan una garantía de rendimiento en otras condiciones.

### Errores de clasificación

Se identificaron cuatro errores durante las pruebas:

| Identidad real | Predicción |
|---|---|
| P09 | P39 |
| P04 | P05 |
| P31 | P06 |
| P09 | P07 |

Se generaron una matriz de confusión, un archivo CSV con las predicciones y un reporte de clasificación.

## Funcionalidades del sistema

El programa principal presenta cuatro opciones:

1. **Detección facial:** activa la cámara web y detecta rostros mediante OpenCV y YuNet.
2. **Reconocimiento facial:** utiliza el modelo ANN para clasificar fotografías de prueba de Olivetti Faces.
3. **Consulta de resultados:** muestra las métricas obtenidas durante el entrenamiento.
4. **Salir:** finaliza la aplicación.

La detección en cámara web y la clasificación de fotografías de Olivetti funcionan como dos modos independientes.

## Archivos principales

| Archivo | Descripción |
|---|---|
| `sistema_facial.py` | Menú principal del sistema. |
| `main.py` | Detección facial mediante cámara web. |
| `capturar_rostros.py` | Captura local de fotografías faciales autorizadas. |
| `preprocesamiento.py` | Normalización y preparación de imágenes. |
| `entrenar_ann.py` | Experimento inicial de entrenamiento con fotografías locales. |
| `entrenar_olivetti.py` | Entrenamiento y evaluación de la ANN con Olivetti Faces. |
| `probar_olivetti.py` | Demostración visual de las predicciones. |
| `requirements.txt` | Dependencias del entorno. |
| `resultados/` | Métricas, predicciones y gráficas generadas. |

## Instalación y ejecución

**1. Crear un entorno virtual:**

`py -m venv .venv`

**2. Activar el entorno en Windows PowerShell:**

`.\.venv\Scripts\Activate.ps1`

**3. Instalar dependencias:**

`python -m pip install -r requirements.txt`

**4. Obtener el detector YuNet:**

Crear la carpeta `modelos/` y descargar `face_detection_yunet_2026may.onnx` desde [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet). Guardar el archivo en `modelos/` con ese nombre exacto.

**5. Entrenar el modelo de reconocimiento:**

`python entrenar_olivetti.py`

El dataset Olivetti se descargará automáticamente mediante scikit-learn si todavía no está disponible en la caché local.

**6. Iniciar el menú principal:**

`python sistema_facial.py`

Para visualizar directamente las predicciones:

`python probar_olivetti.py`

## Limitaciones

El reconocimiento mediante ANN está limitado a las 40 identidades presentes en Olivetti Faces.

El sistema no implementa todavía la identificación fiable de personas desconocidas, la verificación biométrica ni el reconocimiento de identidades en directo mediante la cámara web.

La exactitud obtenida corresponde a una división específica del dataset y puede variar si se modifican las condiciones de entrenamiento.

## Privacidad

Las fotografías faciales capturadas localmente, los modelos serializados y los resultados asociados a rostros propios no se distribuyen en este repositorio. Quedan excluidos mediante `.gitignore`; para reproducir la clasificación de Olivetti es necesario ejecutar `entrenar_olivetti.py`.

Las fotografías de participantes requieren autorización para su captura y utilización.

## Conclusión

El proyecto permitió implementar y evaluar una red neuronal artificial para clasificación de identidades faciales, además de integrar una herramienta de detección facial con OpenCV.

Con una exactitud de prueba del 96.67% y un F1-score macro de 0.9632, el experimento muestra resultados favorables dentro de las condiciones del conjunto Olivetti Faces.

El sistema integra procesamiento de imágenes, reducción de dimensionalidad y aprendizaje automático aplicado a la clasificación facial.

## Fuentes externas

- [Olivetti Faces — scikit-learn](https://scikit-learn.org/stable/datasets/real_world.html#the-olivetti-faces-dataset). Los datos se obtienen mediante `fetch_olivetti_faces`; no se redistribuyen fotografías de ese conjunto.
- [YuNet — OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet). El archivo ONNX se descarga por separado.
