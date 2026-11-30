
from pathlib import Path

import cv2
import joblib
import numpy as np

from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split

from preprocesamiento import preparar_rostro


# Cargar el modelo entrenado
RAIZ = Path(__file__).resolve().parent
RUTA_MODELO = (
    RAIZ / "modelos_entrenados"
    / "modelo_olivetti_ann.pkl"
)

if not RUTA_MODELO.exists():
    print("ERROR: No se encontro el modelo entrenado.")
    raise SystemExit(1)

modelo = joblib.load(RUTA_MODELO)


# Cargar las fotografias de Olivetti
datos = fetch_olivetti_faces(shuffle=False)

# Reproducir exactamente la division del entrenamiento
indices = np.arange(len(datos.target))

_, indices_prueba = train_test_split(
    indices,
    test_size=0.30,
    random_state=42,
    stratify=datos.target
)

print("=== RECONOCIMIENTO FACIAL ===")
print("Fotografias de prueba:", len(indices_prueba))
print("N: siguiente | P: anterior | Q: salir")

posicion = 0

# Mostrar las predicciones con OpenCV
while True:

    indice = indices_prueba[posicion]

    imagen = np.rint(
        datos.images[indice] * 255
    ).astype(np.uint8)

    # Mismo preprocesamiento del entrenamiento
    vector = preparar_rostro(imagen)

    prediccion = int(
        modelo.predict(vector.reshape(1, -1))[0]
    )

    identidad_real = int(datos.target[indice])
    correcto = prediccion == identidad_real

    # Ampliar la fotografia
    vista = cv2.resize(
        imagen,
        (400, 400),
        interpolation=cv2.INTER_NEAREST
    )

    vista = cv2.cvtColor(
        vista, cv2.COLOR_GRAY2BGR
    )

    # Crear espacio para los textos
    vista = cv2.copyMakeBorder(
        vista, 60, 110, 40, 40,
        cv2.BORDER_CONSTANT,
        value=(30, 30, 30)
    )

    color = (0, 255, 0) if correcto else (0, 0, 255)

    cv2.putText(
        vista,
        f"Imagen {posicion + 1}/{len(indices_prueba)}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7, (255, 255, 255), 2
    )

    cv2.putText(
        vista,
        f"Identidad real: P{identidad_real:02d}",
        (20, 490),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7, (255, 255, 255), 2
    )

    cv2.putText(
        vista,
        f"Prediccion ANN: P{prediccion:02d}",
        (20, 525),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7, color, 2
    )

    cv2.putText(
        vista,
        "CORRECTO" if correcto else "INCORRECTO",
        (20, 550),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6, color, 2
    )

    cv2.imshow("Reconocimiento Facial - ANN", vista)

    tecla = cv2.waitKey(0) & 0xFF

    if tecla == ord("q") or tecla == 27:
        break
    elif tecla == ord("n"):
        posicion = (posicion + 1) % len(indices_prueba)
    elif tecla == ord("p"):
        posicion = (posicion - 1) % len(indices_prueba)

cv2.destroyAllWindows()
print("\nPrueba finalizada correctamente.")
