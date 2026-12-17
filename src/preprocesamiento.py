
from pathlib import Path
import argparse
import cv2


# Directorios del proyecto
BASE_DIR = Path(__file__).resolve().parent.parent
DIR_REFERENCIA = BASE_DIR / "data" / "referencia"
DIR_PRUEBAS = BASE_DIR / "data" / "pruebas"


def cargar_imagen(ruta):
    """Carga una imagen desde el disco."""
    imagen = cv2.imread(str(ruta))

    if imagen is None:
        raise FileNotFoundError(
            f"No se pudo cargar la imagen: {ruta}"
        )

    return imagen


def convertir_grises(imagen):
    """Convierte una imagen BGR a escala de grises."""
    return cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)


def mejorar_contraste(imagen_gris):
    """Aplica CLAHE para mejorar el contraste local."""
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    return clahe.apply(imagen_gris)


def preprocesar(ruta_imagen, aplicar_clahe=False):
    """Ejecuta el flujo de preprocesamiento."""
    imagen = cargar_imagen(ruta_imagen)

    imagen_gris = convertir_grises(imagen)

    if aplicar_clahe:
        imagen_procesada = mejorar_contraste(imagen_gris)
    else:
        imagen_procesada = imagen_gris

    return imagen, imagen_procesada


def guardar_imagen(imagen, ruta_salida):
    """Guarda la imagen procesada."""
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)

    if not cv2.imwrite(str(ruta_salida), imagen):
        raise IOError(f"No se pudo guardar: {ruta_salida}")


def main():
    parser = argparse.ArgumentParser(
        description="Preprocesamiento de radiografías médicas"
    )

    parser.add_argument(
        "--imagen",
        default="radiografia_001.png",
        help="Nombre de la imagen dentro de data/referencia"
    )

    parser.add_argument(
        "--clahe",
        action="store_true",
        help="Activar mejora de contraste CLAHE"
    )

    args = parser.parse_args()

    ruta_entrada = DIR_REFERENCIA / args.imagen

    sufijo = "_clahe" if args.clahe else "_grises"
    nombre_salida = Path(args.imagen).stem + sufijo + ".png"
    ruta_salida = DIR_PRUEBAS / nombre_salida

    imagen_original, imagen_procesada = preprocesar(
        ruta_entrada,
        args.clahe
    )

    guardar_imagen(imagen_procesada, ruta_salida)

    print("\nPREPROCESAMIENTO TERMINADO")
    print("--------------------------------")
    print(f"Imagen original: {args.imagen}")
    print(f"Dimensiones: {imagen_original.shape}")
    print(f"Escala de grises: {imagen_procesada.shape}")
    print(f"CLAHE: {'Activado' if args.clahe else 'Desactivado'}")
    print(f"Imagen guardada: {ruta_salida}")


if __name__ == "__main__":
    main()
