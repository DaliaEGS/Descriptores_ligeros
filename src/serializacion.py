
from pathlib import Path
import cv2
import pandas as pd

from src import keypoints_pb2


BASE_DIR = Path(__file__).resolve().parent.parent
DIR_PRUEBAS = BASE_DIR / "data" / "pruebas"
DIR_RESULTADOS = BASE_DIR / "data" / "resultados"


def cargar_imagen(nombre):
    ruta = DIR_PRUEBAS / nombre
    imagen = cv2.imread(str(ruta), cv2.IMREAD_GRAYSCALE)

    if imagen is None:
        raise FileNotFoundError(f"No se pudo cargar: {ruta}")

    return imagen


def extraer_caracteristicas(imagen, algoritmo):
    if algoritmo == "SIFT":
        detector = cv2.SIFT_create(nfeatures=1000)

    elif algoritmo == "ORB":
        detector = cv2.ORB_create(nfeatures=1000)

    else:
        raise ValueError("Algoritmo no reconocido")

    keypoints, descriptores = detector.detectAndCompute(
        imagen, None
    )

    return keypoints, descriptores


def crear_mensaje(nombre_imagen, algoritmo, keypoints, descriptores):
    mensaje = keypoints_pb2.DatosCaracteristicas()

    mensaje.identificador_imagen = nombre_imagen
    mensaje.algoritmo = algoritmo
    mensaje.cantidad_keypoints = len(keypoints)

    if descriptores is not None:
        mensaje.dimension_descriptor = descriptores.shape[1]

        # Serializar la matriz de descriptores como bytes.
        mensaje.descriptores = descriptores.tobytes()

    for kp in keypoints:
        punto = mensaje.puntos.add()

        punto.x = kp.pt[0]
        punto.y = kp.pt[1]
        punto.escala = kp.size
        punto.angulo = kp.angle
        punto.respuesta = kp.response
        punto.octava = kp.octave

    return mensaje


def medir_tamanos(imagen, mensaje):
    # Tamaño de la imagen sin comprimir.
    bytes_raw = imagen.nbytes

    # Tamaño de la imagen comprimida en PNG.
    _, png = cv2.imencode(".png", imagen)
    bytes_png = len(png)

    # Tamaño de la imagen comprimida en JPEG.
    _, jpeg = cv2.imencode(
        ".jpg",
        imagen,
        [cv2.IMWRITE_JPEG_QUALITY, 90]
    )
    bytes_jpeg = len(jpeg)

    # Tamaño del mensaje Protocol Buffers.
    bytes_protobuf = mensaje.ByteSize()

    return {
        "bytes_raw": bytes_raw,
        "bytes_png": bytes_png,
        "bytes_jpeg": bytes_jpeg,
        "bytes_protobuf": bytes_protobuf
    }


def procesar_imagen(nombre_imagen):
    imagen = cargar_imagen(nombre_imagen)
    resultados = []

    for algoritmo in ["SIFT", "ORB"]:
        keypoints, descriptores = extraer_caracteristicas(
            imagen, algoritmo
        )

        mensaje = crear_mensaje(
            nombre_imagen,
            algoritmo,
            keypoints,
            descriptores
        )

        # Convertir el mensaje a bytes.
        datos_serializados = mensaje.SerializeToString()

        # Guardar el mensaje binario.
        nombre_pb = (
            Path(nombre_imagen).stem
            + "_"
            + algoritmo.lower()
            + ".pb"
        )

        ruta_pb = DIR_RESULTADOS / nombre_pb
        ruta_pb.write_bytes(datos_serializados)

        tamanos = medir_tamanos(imagen, mensaje)

        resultado = {
            "imagen": nombre_imagen,
            "algoritmo": algoritmo,
            "keypoints": len(keypoints),
            **tamanos
        }

        resultados.append(resultado)

        print(f"\n{algoritmo}")
        print("-" * 40)
        print(f"Keypoints: {len(keypoints)}")
        print(f"RAW: {tamanos['bytes_raw']} bytes")
        print(f"PNG: {tamanos['bytes_png']} bytes")
        print(f"JPEG: {tamanos['bytes_jpeg']} bytes")
        print(f"Protocol Buffers: {tamanos['bytes_protobuf']} bytes")
        print(f"Archivo: {ruta_pb}")

    return resultados


def main():
    DIR_RESULTADOS.mkdir(parents=True, exist_ok=True)

    archivos = [
        "radiografia_001_grises.png",
        "radiografia_001_clahe.png"
    ]

    resultados_totales = []

    for archivo in archivos:
        print("\n" + "=" * 55)
        print(f"IMAGEN: {archivo}")
        print("=" * 55)

        resultados_totales.extend(
            procesar_imagen(archivo)
        )

    tabla = pd.DataFrame(resultados_totales)

    print("\n" + "=" * 70)
    print("COMPARACIÓN DE TAMAÑOS DE TRANSMISIÓN")
    print("=" * 70)

    print(tabla.to_string(index=False))

    ruta_csv = DIR_RESULTADOS / "comparacion_serializacion.csv"
    tabla.to_csv(ruta_csv, index=False)

    print(f"\nTabla guardada en: {ruta_csv}")


if __name__ == "__main__":
    main()
