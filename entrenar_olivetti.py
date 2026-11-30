
from pathlib import Path
import csv

import joblib
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from preprocesamiento import preparar_rostro


# CONFIGURACIÓN
RAIZ = Path(__file__).resolve().parent

RESULTADOS = RAIZ / "resultados"
MODELOS = RAIZ / "modelos_entrenados"

RESULTADOS.mkdir(exist_ok=True)
MODELOS.mkdir(exist_ok=True)

print("=== RECONOCIMIENTO FACIAL CON ANN ===")
print("Dataset: Olivetti Faces")


# CARGAR DATASET
datos = fetch_olivetti_faces(shuffle=False)

print("\nFotografías:", len(datos.images))
print("Personas:", len(np.unique(datos.target)))


# REPROCESAR IMÁGENES
print("\nPreprocesando fotografías...")

X = []

for imagen in datos.images:

    # Olivetti contiene valores entre 0 y 1.
    # Convertimos a escala de 0 a 255.
    imagen_uint8 = np.rint(
        imagen * 255
    ).astype(np.uint8)

    # Aplicar nuestro preprocesamiento
    vector = preparar_rostro(imagen_uint8)

    X.append(vector)

X = np.array(X, dtype=np.float32)
y = datos.target

indices = np.arange(len(y))


# DIVIDIR ENTRENAMIENTO Y PRUEBA
(
    X_train,
    X_test,
    y_train,
    y_test,
    indices_train,
    indices_test
) = train_test_split(
    X,
    y,
    indices,
    test_size=0.30,
    random_state=42,
    stratify=y
)

print("\nDatos de entrenamiento:", len(X_train))
print("Datos de prueba:", len(X_test))

print("Características por imagen:", X.shape[1])


# CREAR RED NEURONAL
modelo = Pipeline([
    (
        "escalador",
        StandardScaler()
    ),
    (
        "pca",
        PCA(
            n_components=80,
            svd_solver="randomized",
            random_state=42
        )
    ),
    (
        "ann",
        MLPClassifier(
            hidden_layer_sizes=(64,),
            activation="relu",
            solver="lbfgs",
            alpha=1.0,
            max_iter=700,
            random_state=42
        )
    )
])


#  ENTRENAR
print("\nEntrenando red neuronal...")

modelo.fit(X_train, y_train)

print("Entrenamiento finalizado correctamente.")


# EVALUAR MODELO
pred_train = modelo.predict(X_train)
pred_test = modelo.predict(X_test)

exactitud_train = accuracy_score(
    y_train, pred_train
)

exactitud_test = accuracy_score(
    y_test, pred_test
)

f1_macro = f1_score(
    y_test,
    pred_test,
    average="macro",
    zero_division=0
)

aciertos = int(np.sum(y_test == pred_test))

print("\n=== RESULTADOS ===")

print(
    f"Exactitud entrenamiento: "
    f"{exactitud_train * 100:.2f}%"
)

print(
    f"Exactitud prueba: "
    f"{exactitud_test * 100:.2f}%"
)

print(
    f"Fotografías correctas: "
    f"{aciertos}/{len(y_test)}"
)

print(f"F1-score macro: {f1_macro:.4f}")


# REPORTE DE CLASIFICACIÓN
clases = np.arange(40)
nombres = [f"P{i:02d}" for i in clases]

reporte = classification_report(
    y_test,
    pred_test,
    labels=clases,
    target_names=nombres,
    zero_division=0
)

with open(
    RESULTADOS / "olivetti_reporte.txt",
    "w",
    encoding="utf-8"
) as archivo:

    archivo.write("ANN - OLIVETTI FACES\n\n")
    archivo.write(
        f"Entrenamiento: {len(X_train)} imágenes\n"
    )
    archivo.write(
        f"Prueba: {len(X_test)} imágenes\n"
    )
    archivo.write(
        f"Exactitud entrenamiento: "
        f"{exactitud_train * 100:.2f}%\n"
    )
    archivo.write(
        f"Exactitud prueba: "
        f"{exactitud_test * 100:.2f}%\n"
    )
    archivo.write(
        f"F1 macro: {f1_macro:.4f}\n\n"
    )
    archivo.write(reporte)


# MATRIZ DE CONFUSIÓN
matriz = confusion_matrix(
    y_test,
    pred_test,
    labels=clases
)

fig, ax = plt.subplots(figsize=(15, 13))

ConfusionMatrixDisplay(
    confusion_matrix=matriz,
    display_labels=nombres
).plot(
    ax=ax,
    cmap="Blues",
    include_values=False,
    colorbar=False,
    xticks_rotation="vertical"
)

ax.set_title("Matriz de confusion - Olivetti Faces")
fig.tight_layout()

fig.savefig(
    RESULTADOS / "olivetti_matriz_confusion.png",
    dpi=150
)

plt.close(fig)


# GUARDAR PREDICCIONES
with open(
    RESULTADOS / "olivetti_predicciones.csv",
    "w",
    newline="",
    encoding="utf-8"
) as archivo:

    escritor = csv.writer(archivo)

    escritor.writerow([
        "indice_imagen",
        "persona_real",
        "persona_predicha",
        "correcto"
    ])

    for indice, real, predicho in zip(
        indices_test,
        y_test,
        pred_test
    ):
        escritor.writerow([
            int(indice),
            int(real),
            int(predicho),
            int(real == predicho)
        ])


# GUARDAR MODELO ENTRENADO
joblib.dump(
    modelo,
    MODELOS / "modelo_olivetti_ann.pkl"
)

print("\nModelo guardado correctamente.")
print("Reporte y matriz de confusión generados.")
print("Predicciones exportadas.")
print("\n=== PROCESO FINALIZADO ===")
