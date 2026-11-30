
import os

# Utilizar el motor ONNX Runtime de OpenCV 5
os.environ["OPENCV_FORCE_DNN_ENGINE"] = "4"

from pathlib import Path
import cv2

print("=== SISTEMA DE RECONOCIMIENTO FACIAL ===")
print("\nIniciando detector de rostros...")

# Localizar el modelo
ruta_modelo = Path(
    "modelos/face_detection_yunet_2026may.onnx"
)

if not ruta_modelo.is_file():
    print("ERROR: No se encontró el modelo YuNet.")
    raise SystemExit(1)

# Abrir la cámara
camara = cv2.VideoCapture(0)

if not camara.isOpened():
    print("ERROR: No se pudo abrir la cámara.")
    raise SystemExit(1)

try:
    # Crear el detector facial
    detector = cv2.FaceDetectorYN.create(
        str(ruta_modelo),
        "",
        (320, 320),
        0.8,
        0.3,
        5000
    )

    print("Detector facial iniciado correctamente.")
    print("Presiona Q para salir.")

    # Procesar video en tiempo real
    while True:

        correcto, fotograma = camara.read()

        if not correcto:
            print("ERROR: No se pudo leer la cámara.")
            break

        alto, ancho = fotograma.shape[:2]

        # Ajustar detector al tamaño de la imagen
        detector.setInputSize((ancho, alto))

        # Detectar rostros
        _, rostros = detector.detect(fotograma)

        cantidad = 0 if rostros is None else len(rostros)

        # Dibujar rectángulos
        if rostros is not None:

            for rostro in rostros:

                x, y, w, h = rostro[:4].astype(int)

                cv2.rectangle(
                    fotograma,
                    (x, y),
                    (x + w, y + h),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    fotograma,
                    "Rostro detectado",
                    (x, max(y - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

        # Mostrar cantidad de rostros
        cv2.putText(
            fotograma,
            f"Rostros detectados: {cantidad}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        # Mostrar imagen
        cv2.imshow(
            "Detección facial - cámara",
            fotograma
        )

        # Cerrar con Q
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    # Liberar recursos
    camara.release()
    cv2.destroyAllWindows()
    print("\nCámara cerrada correctamente.")
