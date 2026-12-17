
from pathlib import Path
import numpy as np

from src import keypoints_pb2


BASE_DIR = Path(__file__).resolve().parent.parent
DIR_RESULTADOS = BASE_DIR / "data" / "resultados"


def recibir_mensaje(ruta):
    mensaje = keypoints_pb2.DatosCaracteristicas()

    datos = ruta.read_bytes()
    mensaje.ParseFromString(datos)

    return mensaje


def reconstruir_descriptores(mensaje):
    if mensaje.algoritmo == "SIFT":
        tipo = np.float32

    elif mensaje.algoritmo == "ORB":
        tipo = np.uint8

    else:
        raise ValueError(
            f"Algoritmo desconocido: {mensaje.algoritmo}"
        )

    if mensaje.cantidad_keypoints == 0:
        return np.empty(
            (0, mensaje.dimension_descriptor),
            dtype=tipo
        )

    descriptores = np.frombuffer(
        mensaje.descriptores,
        dtype=tipo
    )

    descriptores = descriptores.reshape(
        mensaje.cantidad_keypoints,
        mensaje.dimension_descriptor
    )

    return descriptores


def verificar_archivo(nombre_archivo):
    ruta = DIR_RESULTADOS / nombre_archivo

    mensaje = recibir_mensaje(ruta)
    descriptores = reconstruir_descriptores(mensaje)

    cantidad_puntos = len(mensaje.puntos)

    correcto = (
        cantidad_puntos == mensaje.cantidad_keypoints
        and descriptores.shape[0] == mensaje.cantidad_keypoints
        and descriptores.shape[1] == mensaje.dimension_descriptor
    )

    print("\n" + "=" * 50)
    print(f"ARCHIVO: {nombre_archivo}")
    print("=" * 50)

    print(f"Imagen: {mensaje.identificador_imagen}")
    print(f"Algoritmo: {mensaje.algoritmo}")
    print(f"Keypoints declarados: {mensaje.cantidad_keypoints}")
    print(f"Keypoints recibidos: {cantidad_puntos}")
    print(f"Forma de descriptores: {descriptores.shape}")
    print(f"Tipo de datos: {descriptores.dtype}")
    print(f"Bytes recuperados: {descriptores.nbytes}")
    print(f"Verificación: {'CORRECTA' if correcto else 'ERROR'}")

    if not correcto:
        raise ValueError("Los datos recibidos no coinciden.")

    return correcto


def main():
    archivos = [
        "radiografia_001_grises_sift.pb",
        "radiografia_001_grises_orb.pb",
        "radiografia_001_clahe_sift.pb",
        "radiografia_001_clahe_orb.pb"
    ]

    resultados = []

    for archivo in archivos:
        resultados.append(verificar_archivo(archivo))

    print("\n" + "=" * 50)
    print("RESULTADO GENERAL")
    print("=" * 50)

    if all(resultados):
        print("TODOS LOS MENSAJES SE RECUPERARON CORRECTAMENTE.")
    else:
        print("SE DETECTARON ERRORES.")


if __name__ == "__main__":
    main()
