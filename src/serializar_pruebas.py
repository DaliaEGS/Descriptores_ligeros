
from pathlib import Path

from src.serializacion import (
    cargar_imagen,
    extraer_caracteristicas,
    crear_mensaje
)

BASE_DIR = Path(__file__).resolve().parent.parent
DIR_RESULTADOS = BASE_DIR / "data" / "resultados"

IMAGENES = [
    "radiografia_001_rot15_esc1.0.png",
    "radiografia_001_rot30_esc1.2.png"
]


def main():

    DIR_RESULTADOS.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("SERIALIZACION DE IMAGENES DE PRUEBA")
    print("=" * 60)

    for nombre_imagen in IMAGENES:

        imagen = cargar_imagen(nombre_imagen)

        print(f"\nImagen: {nombre_imagen}")

        for algoritmo in ["SIFT", "ORB"]:

            keypoints, descriptores = extraer_caracteristicas(
                imagen,
                algoritmo
            )

            if descriptores is None:
                print(f"{algoritmo}: no se detectaron descriptores.")
                continue

            mensaje = crear_mensaje(
                nombre_imagen,
                algoritmo,
                keypoints,
                descriptores
            )

            nombre_pb = (
                Path(nombre_imagen).stem
                + "_"
                + algoritmo.lower()
                + ".pb"
            )

            ruta = DIR_RESULTADOS / nombre_pb

            ruta.write_bytes(
                mensaje.SerializeToString()
            )

            print(f"  Algoritmo: {algoritmo}")
            print(f"  Keypoints: {len(keypoints)}")
            print(f"  Dimensiones: {descriptores.shape}")
            print(f"  Archivo: {nombre_pb}")
            print(f"  Tamaño: {ruta.stat().st_size} bytes")

    print("\nSERIALIZACION TERMINADA.")


if __name__ == "__main__":
    main()
