
from pathlib import Path
import cv2
import numpy as np


BASE_DIR = Path(__file__).resolve().parent.parent
DIR_REFERENCIA = BASE_DIR / "data" / "referencia"
DIR_PRUEBAS = BASE_DIR / "data" / "pruebas"


def generar_transformacion(nombre, angulo, escala):
    ruta = DIR_REFERENCIA / nombre

    imagen = cv2.imread(str(ruta), cv2.IMREAD_GRAYSCALE)

    if imagen is None:
        raise FileNotFoundError(f"No se encontró: {ruta}")

    alto, ancho = imagen.shape

    centro = (ancho // 2, alto // 2)

    matriz = cv2.getRotationMatrix2D(
        centro,
        angulo,
        escala
    )

    transformada = cv2.warpAffine(
        imagen,
        matriz,
        (ancho, alto),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )

    nombre_salida = (
        f"{Path(nombre).stem}_rot{angulo}_esc{escala}.png"
    )

    ruta_salida = DIR_PRUEBAS / nombre_salida

    cv2.imwrite(str(ruta_salida), transformada)

    print(f"\nImagen generada: {nombre_salida}")
    print(f"Dimensiones: {transformada.shape}")
    print(f"Rotación: {angulo} grados")
    print(f"Escala: {escala}")
    print(f"Transformación guardada: {ruta_salida}")


def main():
    DIR_PRUEBAS.mkdir(parents=True, exist_ok=True)

    generar_transformacion(
        "radiografia_001.png",
        angulo=15,
        escala=1.0
    )

    generar_transformacion(
        "radiografia_001.png",
        angulo=30,
        escala=1.2
    )


if __name__ == "__main__":
    main()
