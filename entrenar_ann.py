
from pathlib import Path
import csv

import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np

from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from preprocesamiento import preparar_rostro


# CONFIGURACIÓN
RAIZ = Path(__file__).resolve().parent
DATOS = RAIZ / "data" / "rostros"
RESULTADOS = RAIZ / "resultados"
MODELOS = RAIZ / "modelos_entrenados"

RESULTADOS.mkdir(exist_ok=True)
MODELOS.mkdir(exist_ok=True)


# CARGAR FOTOGRAFÍAS
def cargar_sesion(personas, numero_sesion):

    imagenes = []
    etiquetas = []
    archivos = []

    for persona in personas:

        carpeta = DATOS / persona / f"sesion_{numero_sesion}"

        rutas = sorted(carpeta.glob("*.png"))

        if not rutas:
            raise ValueError(
                f"No hay imágenes en: {carpeta}"
            )

        for ruta in rutas:

            imagen = cv2.imread(
                str(ruta),
                cv2.IMREAD_GRAYSCALE
            )

            if imagen is None:
                raise ValueError(
                    f"No se pudo leer: {ruta}"
                )

            vector = preparar_rostro(imagen)

            imagenes.append(vector)
            etiquetas.append(persona)
            archivos.append(ruta.name)

    return (
        np.array(imagenes),
        np.array(etiquetas),
        archivos
    )


# PREPARAR EL DATASET
print("=== ENTRENAMIENTO DE RED NEURONAL ===")

personas = sorted(
    carpeta.name
    for carpeta in DATOS.iterdir()
    if carpeta.is_dir()
)

if len(personas) < 2:
    raise ValueError(
        "Necesitamos al menos dos personas registradas."
    )

print("\nPersonas registradas:", personas)

# Sesión 1: entrenamiento
X_train, y_train, _ = cargar_sesion(
    personas, 1
)

# Sesión 2: pruebas
X_test, y_test, archivos_test = cargar_sesion(
    personas, 2
)

print("\nDatos de entrenamiento:", len(X_train))
print("Datos de prueba:", len(X_test))

print("\nDistribución de entrenamiento:")
for persona in personas:
    print(persona, ":", np.sum(y_train == persona))

print("\nDistribución de prueba:")
for persona in personas:
    print(persona, ":", np.sum(y_test == persona))


# CREAR LA RED NEURONAL
modelo = Pipeline([
    (
        "escalador",
        StandardScaler()
    ),
    (
        "pca",
        PCA(
            n_components=0.95,
            svd_solver="full"
        )
    ),
    (
        "ann",
        MLPClassifier(
            hidden_layer_sizes=(32,),
            activation="relu",
            solver="lbfgs",
            alpha=1.0,
            max_iter=500,
            random_state=42
        )
    )
])


# ENTRENAR
print("\nEntrenando red neuronal...")

modelo.fit(X_train, y_train)

print("Entrenamiento finalizado correctamente.")


# REALIZAR PREDICCIONES
pred_train = modelo.predict(X_train)
pred_test = modelo.predict(X_test)

exactitud_train = accuracy_score(
    y_train, pred_train
)

exactitud_test = accuracy_score(
    y_test, pred_test
)

print("\n=== RESULTADOS ===")

print(
    f"Exactitud entrenamiento: "
    f"{exactitud_train * 100:.2f}%"
)

print(
    f"Exactitud prueba: "
    f"{exactitud_test * 100:.2f}%"
)

print("\nReporte de clasificación:")

reporte = classification_report(
    y_test,
    pred_test,
    labels=personas,
    zero_division=0
)

print(reporte)


# MATRIZ DE CONFUSIÓN
matriz = confusion_matrix(
    y_test,
    pred_test,
    labels=personas
)

fig, ax = plt.subplots(figsize=(7, 5))

ConfusionMatrixDisplay(
    confusion_matrix=matriz,
    display_labels=personas
).plot(
    ax=ax,
    cmap="Blues",
    colorbar=False,
    values_format="d"
)

ax.set_title("Matriz de Confusión - ANN Facial")

fig.tight_layout()

fig.savefig(
    RESULTADOS / "matriz_confusion.png",
    dpi=150
)

plt.close(fig)


# EXPORTAR PREDICCIONES
with open(
    RESULTADOS / "predicciones.csv",
    "w",
    newline="",
    encoding="utf-8"
) as archivo:

    escritor = csv.writer(archivo)

    escritor.writerow([
        "archivo",
        "persona_real",
        "persona_predicha",
        "correcto"
    ])

    for nombre, real, predicho in zip(
        archivos_test, y_test, pred_test
    ):
        escritor.writerow([
            nombre,
            real,
            predicho,
            int(real == predicho)
        ])


#  GUARDAR MÉTRICAS
with open(
    RESULTADOS / "reporte_clasificacion.txt",
    "w",
    encoding="utf-8"
) as archivo:

    archivo.write("RESULTADOS DE LA ANN FACIAL\n\n")
    archivo.write(
        f"Entrenamiento: {len(X_train)} imágenes\n"
    )
    archivo.write(
        f"Prueba: {len(X_test)} imágenes\n\n"
    )
    archivo.write(
        f"Exactitud entrenamiento: "
        f"{exactitud_train * 100:.2f}%\n"
    )
    archivo.write(
        f"Exactitud prueba: "
        f"{exactitud_test * 100:.2f}%\n\n"
    )
    archivo.write(reporte)


# GUARDAR MODELO
joblib.dump(
    modelo,
    MODELOS / "modelo_ann.pkl"
)

print("\nModelo guardado correctamente.")
print("Resultados exportados.")
print("\n=== PROCESO FINALIZADO ===")
