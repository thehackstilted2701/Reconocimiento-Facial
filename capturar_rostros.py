
import os
os.environ["OPENCV_FORCE_DNN_ENGINE"] = "4"

import argparse
import re
from pathlib import Path

import cv2


# Configuración
RAIZ = Path(__file__).resolve().parent
MODELO = RAIZ / "modelos" / "face_detection_yunet_2026may.onnx"

parser = argparse.ArgumentParser(
    description="Captura de rostros para entrenamiento de ANN"
)
parser.add_argument("--persona", required=True)
parser.add_argument("--sesion", type=int, required=True)
parser.add_argument("--cantidad", type=int, default=30)
args = parser.parse_args()

# Validar los parámetros
if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.persona):
    parser.error("Usa letras, números, guiones o guion bajo.")

if args.sesion < 1 or args.cantidad < 1:
    parser.error("La sesión y la cantidad deben ser positivas.")

if not MODELO.is_file():
    print("ERROR: No se encontró el modelo YuNet.")
    raise SystemExit(1)

# Crear carpeta de fotografías
destino = (
    RAIZ / "data" / "rostros"
    / args.persona / f"sesion_{args.sesion}"
)
destino.mkdir(parents=True, exist_ok=True)

# Evitar sobrescribir imágenes anteriores
indice = 1
while (destino / f"rostro_{indice:04d}.png").exists():
    indice += 1

# Iniciar cámara y detector
camara = cv2.VideoCapture(0)

if not camara.isOpened():
    print("ERROR: No se pudo abrir la cámara.")
    raise SystemExit(1)

try:
    detector = cv2.FaceDetectorYN.create(
        str(MODELO), "", (320, 320),
        0.8, 0.3, 5000
    )

    capturadas = 0

    print(f"\nRegistrando: {args.persona}")
    print(f"Sesión: {args.sesion}")
    print("ESPACIO: guardar fotografía")
    print("Q: salir")

    while capturadas < args.cantidad:

        correcto, fotograma = camara.read()

        if not correcto:
            print("No se pudo capturar un fotograma.")
            break

        alto, ancho = fotograma.shape[:2]
        detector.setInputSize((ancho, alto))

        _, rostros = detector.detect(fotograma)

        vista = fotograma.copy()
        recorte = None

        # Capturar solamente cuando haya un rostro
        if rostros is not None and len(rostros) == 1:

            x, y, w, h = rostros[0][:4].astype(int)

            if w >= 70 and h >= 70:

                # Ampliar ligeramente el recorte
                margen_x = int(w * 0.15)
                margen_y = int(h * 0.15)

                x1 = max(0, x - margen_x)
                y1 = max(0, y - margen_y)
                x2 = min(ancho, x + w + margen_x)
                y2 = min(alto, y + h + margen_y)

                recorte = fotograma[y1:y2, x1:x2]

                cv2.rectangle(
                    vista, (x1, y1), (x2, y2),
                    (0, 255, 0), 2
                )

        # Instrucciones en pantalla
        cv2.putText(
            vista,
            f"Fotos: {capturadas}/{args.cantidad}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (0, 255, 0), 2
        )

        cv2.putText(
            vista,
            "ESPACIO: Guardar | Q: Salir",
            (10, alto - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55, (255, 255, 255), 2
        )

        cv2.imshow("Captura de Rostros", vista)

        tecla = cv2.waitKey(1) & 0xFF

        if tecla == ord("q"):
            break

        if tecla == 32:
            if recorte is None or recorte.size == 0:
                print("Coloca un solo rostro frente a la cámara.")
                continue

            # Convertir a escala de grises
            gris = cv2.cvtColor(
                recorte, cv2.COLOR_BGR2GRAY
            )

            # Normalizar las dimensiones
            imagen = cv2.resize(gris, (100, 100))

            archivo = destino / f"rostro_{indice:04d}.png"

            if cv2.imwrite(str(archivo), imagen):
                capturadas += 1
                indice += 1
                print(
                    f"Fotografía {capturadas}/"
                    f"{args.cantidad} guardada"
                )
            else:
                print("No se pudo guardar la fotografía.")

finally:
    camara.release()
    cv2.destroyAllWindows()

print(f"\nCaptura finalizada: {capturadas} fotografías nuevas.")
print(f"Guardadas en: {destino}")
