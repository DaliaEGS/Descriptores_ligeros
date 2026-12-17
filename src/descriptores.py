
from pathlib import Path
import time
import cv2
import pandas as pd
import statistics


BASE_DIR = Path(__file__).resolve().parent.parent
DIR_PRUEBAS = BASE_DIR / "data" / "pruebas"
DIR_RESULTADOS = BASE_DIR / "data" / "resultados"

REPETICIONES = 5


def cargar_imagen(ruta):
    imagen = cv2.imread(str(ruta), cv2.IMREAD_GRAYSCALE)

    if imagen is None:
        raise FileNotFoundError(f"No se pudo cargar: {ruta}")

    return imagen


def medir_algoritmo(imagen, nombre):
    if nombre == "SIFT":
        detector = cv2.SIFT_create(nfeatures=1000)
    elif nombre == "ORB":
        detector = cv2.ORB_create(nfeatures=1000)
    else:
        raise ValueError("Algoritmo no reconocido")

    # Ejecución de calentamiento: no se incluye en las mediciones.
    detector.detectAndCompute(imagen, None)

    tiempos = []
    keypoints = None
    descriptores = None

    for _ in range(REPETICIONES):
        inicio = time.perf_counter()

        kp, desc = detector.detectAndCompute(imagen, None)

        fin = time.perf_counter()

        tiempos.append((fin - inicio) * 1000)
        keypoints = kp
        descriptores = desc

    tiempo_mediano = statistics.median(tiempos)

    cantidad = len(keypoints)

    bytes_descriptores = (
        descriptores.nbytes if descriptores is not None else 0
    )

    dimension = (
        descriptores.shape[1] if descriptores is not None else 0
    )

    return {
        "algoritmo": nombre,
        "keypoints": cantidad,
        "dimension_descriptor": dimension,
        "bytes_descriptores": bytes_descriptores,
        "tiempo_mediano_ms": round(tiempo_mediano, 4),
        "tiempos_repeticiones_ms": tiempos
    }


def analizar_imagen(nombre_archivo):
    imagen = cargar_imagen(DIR_PRUEBAS / nombre_archivo)

    resultados = []

    for algoritmo in ["SIFT", "ORB"]:
        resultado = medir_algoritmo(imagen, algoritmo)
        resultado["imagen"] = nombre_archivo
        resultados.append(resultado)

        print(f"\n{algoritmo}")
        print("-" * 40)
        print(f"Keypoints: {resultado['keypoints']}")
        print(f"Dimensión: {resultado['dimension_descriptor']}")
        print(f"Tamaño: {resultado['bytes_descriptores']} bytes")
        print(f"Tiempos: {resultado['tiempos_repeticiones_ms']}")
        print(f"Mediana: {resultado['tiempo_mediano_ms']} ms")

    return resultados


def main():
    DIR_RESULTADOS.mkdir(parents=True, exist_ok=True)

    archivos = [
        "radiografia_001_grises.png",
        "radiografia_001_clahe.png"
    ]

    resultados_totales = []

    for archivo in archivos:
        print("\n" + "=" * 50)
        print(f"IMAGEN: {archivo}")
        print("=" * 50)

        resultados_totales.extend(analizar_imagen(archivo))

    tabla = pd.DataFrame(resultados_totales)

    columnas = [
        "imagen",
        "algoritmo",
        "keypoints",
        "dimension_descriptor",
        "bytes_descriptores",
        "tiempo_mediano_ms"
    ]

    print("\n" + "=" * 50)
    print("COMPARACIÓN FINAL")
    print("=" * 50)
    print(tabla[columnas].to_string(index=False))

    ruta_csv = DIR_RESULTADOS / "comparacion_descriptores.csv"
    tabla[columnas].to_csv(ruta_csv, index=False)

    print(f"\nResultados guardados en: {ruta_csv}")


if __name__ == "__main__":
    main()
