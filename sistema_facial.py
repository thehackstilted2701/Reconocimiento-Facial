
from pathlib import Path
import subprocess
import sys


RAIZ = Path(__file__).resolve().parent


def ejecutar_programa(nombre):
    """Ejecuta un módulo del proyecto."""

    ruta = RAIZ / nombre

    if not ruta.is_file():
        print(f"ERROR: No se encontró {nombre}")
        return

    subprocess.run(
        [sys.executable, str(ruta)],
        cwd=str(RAIZ),
        check=False
    )


def mostrar_menu():

    while True:

        print("\n" + "=" * 45)
        print(" SISTEMA DE RECONOCIMIENTO FACIAL")
        print(" OpenCV + Red Neuronal Artificial")
        print("=" * 45)

        print("\n1. Detectar rostros con cámara web")
        print("2. Reconocer personas de Olivetti Faces")
        print("3. Consultar resultados de la ANN")
        print("4. Salir")

        opcion = input("\nSelecciona una opción: ").strip()

        if opcion == "1":
            print("\nIniciando detección facial...")
            ejecutar_programa("main.py")

        elif opcion == "2":
            print("\nIniciando reconocimiento con ANN...")
            ejecutar_programa("probar_olivetti.py")

        elif opcion == "3":
            reporte = RAIZ / "resultados" / "olivetti_reporte.txt"

            if reporte.is_file():
                print("\n" + reporte.read_text(
                    encoding="utf-8"
                ))
            else:
                print("\nNo se encontró el reporte.")

        elif opcion == "4":
            print("\nPrograma finalizado.")
            break

        else:
            print("\nOpción no válida.")


if __name__ == "__main__":
    mostrar_menu()
