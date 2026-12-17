
from pathlib import Path
import socket
import struct

import cv2
import numpy as np

from src import keypoints_pb2


BASE_DIR = Path(__file__).resolve().parent.parent
DIR_PRUEBAS = BASE_DIR / "data" / "pruebas"
DIR_RESULTADOS = BASE_DIR / "data" / "resultados"

HOST = "0.0.0.0"
PUERTO = 5000
TAMANO_MAXIMO = 50 * 1024 * 1024
CANTIDAD_MENSAJES = 4
RATIO_LOWE = 0.75


def recibir_exactamente(conexion, cantidad):
    datos = bytearray()

    while len(datos) < cantidad:
        bloque = conexion.recv(cantidad - len(datos))

        if not bloque:
            raise ConnectionError(
                "La conexión se cerró antes de recibir todos los datos."
            )

        datos.extend(bloque)

    return bytes(datos)


def recibir_mensaje_tcp(conexion):
    encabezado = recibir_exactamente(conexion, 4)
    tamano = struct.unpack("!I", encabezado)[0]

    if tamano == 0 or tamano > TAMANO_MAXIMO:
        raise ValueError(f"Tamaño de mensaje inválido: {tamano}")

    datos = recibir_exactamente(conexion, tamano)

    mensaje = keypoints_pb2.DatosCaracteristicas()
    mensaje.ParseFromString(datos)

    return mensaje, tamano


def reconstruir_descriptores(mensaje):

    if mensaje.algoritmo == "SIFT":
        tipo = np.float32
    elif mensaje.algoritmo == "ORB":
        tipo = np.uint8
    else:
        raise ValueError("Algoritmo desconocido.")

    if mensaje.cantidad_keypoints == 0:
        return np.empty(
            (0, mensaje.dimension_descriptor),
            dtype=tipo
        )

    descriptores = np.frombuffer(
        mensaje.descriptores,
        dtype=tipo
    )

    return descriptores.reshape(
        mensaje.cantidad_keypoints,
        mensaje.dimension_descriptor
    )


def reconstruir_keypoints(mensaje):

    puntos = []

    for punto in mensaje.puntos:
        kp = cv2.KeyPoint(
            float(punto.x),
            float(punto.y),
            float(punto.escala),
            float(punto.angulo),
            float(punto.respuesta),
            int(punto.octava)
        )

        puntos.append(kp)

    return puntos


def emparejar_con_referencia(mensaje, descriptores_recibidos):

    ruta_referencia = DIR_PRUEBAS / "radiografia_001_grises.png"

    imagen_referencia = cv2.imread(
        str(ruta_referencia),
        cv2.IMREAD_GRAYSCALE
    )

    imagen_prueba = cv2.imread(
        str(DIR_PRUEBAS / mensaje.identificador_imagen),
        cv2.IMREAD_GRAYSCALE
    )

    if imagen_referencia is None or imagen_prueba is None:
        raise FileNotFoundError(
            "No se pudo cargar la imagen de referencia o de prueba."
        )

    if mensaje.algoritmo == "SIFT":
        detector = cv2.SIFT_create(nfeatures=1000)
        norma = cv2.NORM_L2
    else:
        detector = cv2.ORB_create(nfeatures=1000)
        norma = cv2.NORM_HAMMING

    kp_referencia, desc_referencia = detector.detectAndCompute(
        imagen_referencia, None
    )

    if desc_referencia is None or len(desc_recriptores := descriptores_recibidos) < 2:
        print("No hay suficientes descriptores para emparejar.")
        return

    matcher = cv2.BFMatcher(norma)

    pares = matcher.knnMatch(
        desc_referencia,
        desc_recriptores,
        k=2
    )

    buenas = []

    for par in pares:
        if len(par) == 2:
            m, n = par

            if m.distance < RATIO_LOWE * n.distance:
                buenas.append(m)

    print("\nEMPARAJAMIENTO CON REFERENCIA")
    print("-" * 50)
    print(f"Referencia: radiografia_001_grises.png")
    print(f"Imagen recibida: {mensaje.identificador_imagen}")
    print(f"Algoritmo: {mensaje.algoritmo}")
    print(f"Coincidencias Lowe: {len(buenas)}")

    kp_recibidos = reconstruir_keypoints(mensaje)

    visualizacion = cv2.drawMatches(
        imagen_referencia,
        kp_referencia,
        imagen_prueba,
        kp_recibidos,
        buenas,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    nombre_salida = (
        Path(mensaje.identificador_imagen).stem
        + "_"
        + mensaje.algoritmo.lower()
        + "_tcp_lowe.png"
    )

    ruta_salida = DIR_RESULTADOS / nombre_salida

    cv2.imwrite(str(ruta_salida), visualizacion)

    print(f"Visualización guardada: {ruta_salida.name}")


def verificar_mensaje(mensaje, tamano):

    descriptores = reconstruir_descriptores(mensaje)

    correcto = (
        len(mensaje.puntos) == mensaje.cantidad_keypoints
        and descriptores.shape[0] == mensaje.cantidad_keypoints
        and descriptores.shape[1] == mensaje.dimension_descriptor
    )

    print("\n" + "=" * 55)
    print("MENSAJE RECIBIDO POR TCP")
    print("=" * 55)
    print(f"Imagen: {mensaje.identificador_imagen}")
    print(f"Algoritmo: {mensaje.algoritmo}")
    print(f"Keypoints: {len(mensaje.puntos)}")
    print(f"Dimensión: {descriptores.shape}")
    print(f"Tipo: {descriptores.dtype}")
    print(f"Tamaño del mensaje: {tamano} bytes")
    print(f"Verificación: {'CORRECTA' if correcto else 'ERROR'}")

    if not correcto:
        raise ValueError("Los datos recibidos no coinciden.")

    emparejar_con_referencia(mensaje, descriptores)


def iniciar_receptor():

    servidor = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    servidor.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    servidor.bind((HOST, PUERTO))
    servidor.listen(CANTIDAD_MENSAJES)

    print("=" * 55)
    print("RECEPTOR TCP CON EMPAREJAMIENTO LOWE")
    print("=" * 55)
    print(f"Esperando {CANTIDAD_MENSAJES} mensajes...")

    try:
        for numero in range(1, CANTIDAD_MENSAJES + 1):

            conexion, direccion = servidor.accept()

            with conexion:
                print(f"\nConexión {numero}/{CANTIDAD_MENSAJES}: {direccion}")

                mensaje, tamano = recibir_mensaje_tcp(conexion)
                verificar_mensaje(mensaje, tamano)

    finally:
        servidor.close()

    print("\nLOS CUATRO MENSAJES FUERON PROCESADOS.")


if __name__ == "__main__":
    iniciar_receptor()
