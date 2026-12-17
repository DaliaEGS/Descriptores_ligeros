
from pathlib import Path
import socket
import struct
import time

HOST = "127.0.0.1"
PUERTO = 5000

BASE_DIR = Path(__file__).resolve().parent.parent
DIR_RESULTADOS = BASE_DIR / "data" / "resultados"

ARCHIVOS = [
    "radiografia_001_rot15_esc1.0_sift.pb",
    "radiografia_001_rot15_esc1.0_orb.pb",
    "radiografia_001_rot30_esc1.2_sift.pb",
    "radiografia_001_rot30_esc1.2_orb.pb"
]


def enviar_archivo(nombre_archivo):

    ruta = DIR_RESULTADOS / nombre_archivo

    if not ruta.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo: {ruta}"
        )

    datos = ruta.read_bytes()

    # Encabezado de 4 bytes con el tamaño del mensaje
    encabezado = struct.pack("!I", len(datos))

    print("\n" + "=" * 55)
    print(f"ENVIANDO: {nombre_archivo}")
    print("=" * 55)

    inicio = time.perf_counter()

    with socket.create_connection(
        (HOST, PUERTO),
        timeout=10
    ) as cliente:

        cliente.sendall(encabezado + datos)

    tiempo_ms = (
        time.perf_counter() - inicio
    ) * 1000

    print(f"Tamaño enviado: {len(datos)} bytes")
    print(f"Tiempo de envío: {tiempo_ms:.4f} ms")

    return {
        "archivo": nombre_archivo,
        "bytes": len(datos),
        "tiempo_ms": tiempo_ms
    }


def main():

    resultados = []

    for archivo in ARCHIVOS:

        resultado = enviar_archivo(archivo)
        resultados.append(resultado)

        # Pausa para permitir que el receptor
        # procese cada mensaje antes del siguiente.
        time.sleep(0.5)

    print("\n" + "=" * 55)
    print("RESUMEN DEL ENVÍO")
    print("=" * 55)

    for resultado in resultados:
        print(
            f"{resultado['archivo']}: "
            f"{resultado['bytes']} bytes, "
            f"{resultado['tiempo_ms']:.4f} ms"
        )


if __name__ == "__main__":
    main()
