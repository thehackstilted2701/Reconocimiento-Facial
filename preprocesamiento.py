
import cv2
import numpy as np

TAMANO_ROSTRO = (48, 48)


def preparar_rostro(imagen):
    """
    Prepara una imagen facial para
    utilizarla en la red neuronal.
    """

    if imagen is None or imagen.size == 0:
        raise ValueError("La imagen del rostro está vacía.")

    # Convertir a escala de grises
    if len(imagen.shape) == 3:
        imagen = cv2.cvtColor(
            imagen,
            cv2.COLOR_BGR2GRAY
        )

    # Redimensionar a 48 x 48
    imagen = cv2.resize(
        imagen,
        TAMANO_ROSTRO,
        interpolation=cv2.INTER_AREA
    )

    # Mejorar el contraste
    imagen = cv2.equalizeHist(imagen)

    # Normalizar los píxeles
    vector = imagen.astype(np.float32) / 255.0

    # Convertir la matriz en un vector
    return vector.flatten()
