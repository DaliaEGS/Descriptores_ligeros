
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import time


BASE_DIR = Path(__file__).resolve().parent.parent
DIR_REFERENCIA = BASE_DIR / "data" / "referencia"
DIR_PRUEBAS = BASE_DIR / "data" / "pruebas"
DIR_RESULTADOS = BASE_DIR / "data" / "resultados"

IMAGEN_ORIGINAL = "radiografia_001.png"

PRUEBAS = [
    {
        "archivo": "radiografia_001_rot15_esc1.0.png",
        "angulo": 15,
        "escala": 1.0
    },
    {
        "archivo": "radiografia_001_rot30_esc1.2.png",
        "angulo": 30,
        "escala": 1.2
    }
]

UMBRAL_LOWE = 0.75
UMBRAL_GEOMETRICO = 3.0


def cargar_imagen(ruta):
    imagen = cv2.imread(str(ruta), cv2.IMREAD_GRAYSCALE)

    if imagen is None:
        raise FileNotFoundError(f"No se pudo cargar: {ruta}")

    return imagen


def extraer_caracteristicas(imagen, algoritmo):
    if algoritmo == "SIFT":
        detector = cv2.SIFT_create(nfeatures=1000)
    else:
        detector = cv2.ORB_create(nfeatures=1000)

    keypoints, descriptores = detector.detectAndCompute(
        imagen, None
    )

    return keypoints, descriptores


def crear_transformacion(imagen, angulo, escala):
    alto, ancho = imagen.shape
    centro = (ancho // 2, alto // 2)

    matriz = cv2.getRotationMatrix2D(
        centro,
        angulo,
        escala
    )

    return matriz


def emparejar(descriptores_originales, descriptores_prueba, algoritmo):
    if algoritmo == "SIFT":
        norma = cv2.NORM_L2
    else:
        norma = cv2.NORM_HAMMING

    matcher = cv2.BFMatcher(norma)

    pares = matcher.knnMatch(
        descriptores_originales,
        descriptores_prueba,
        k=2
    )

    buenas = []

    for par in pares:
        if len(par) == 2:
            m, n = par

            if m.distance < UMBRAL_LOWE * n.distance:
                buenas.append(m)

    return buenas


def evaluar_geometria(
    keypoints_originales,
    keypoints_prueba,
    coincidencias,
    matriz
):
    correctas = 0

    for coincidencia in coincidencias:
        punto_original = np.array(
            keypoints_originales[coincidencia.queryIdx].pt
        )

        punto_prueba = np.array(
            keypoints_prueba[coincidencia.trainIdx].pt
        )

        x, y = punto_original

        punto_esperado = np.array([
            matriz[0, 0] * x + matriz[0, 1] * y + matriz[0, 2],
            matriz[1, 0] * x + matriz[1, 1] * y + matriz[1, 2]
        ])

        error = np.linalg.norm(
            punto_esperado - punto_prueba
        )

        if error <= UMBRAL_GEOMETRICO:
            correctas += 1

    return correctas


def guardar_visualizacion(
    original,
    prueba,
    keypoints_originales,
    keypoints_prueba,
    coincidencias,
    algoritmo,
    nombre_prueba
):
    visualizacion = cv2.drawMatches(
        original,
        keypoints_originales,
        prueba,
        keypoints_prueba,
        coincidencias,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    nombre = (
        f"coincidencias_{algoritmo.lower()}_"
        f"{Path(nombre_prueba).stem}.png"
    )

    ruta = DIR_RESULTADOS / nombre

    cv2.imwrite(str(ruta), visualizacion)

    return ruta


def evaluar_prueba(original, prueba_info, algoritmo):
    prueba = cargar_imagen(
        DIR_PRUEBAS / prueba_info["archivo"]
    )

    kp_original, desc_original = extraer_caracteristicas(
        original, algoritmo
    )

    kp_prueba, desc_prueba = extraer_caracteristicas(
        prueba, algoritmo
    )

    if desc_original is None or desc_prueba is None:
        raise ValueError(
            f"No se encontraron descriptores suficientes: {algoritmo}"
        )

    inicio = time.perf_counter()

    coincidencias = emparejar(
        desc_original,
        desc_prueba,
        algoritmo
    )

    tiempo_ms = (time.perf_counter() - inicio) * 1000

    matriz = crear_transformacion(
        original,
        prueba_info["angulo"],
        prueba_info["escala"]
    )

    correctas = evaluar_geometria(
        kp_original,
        kp_prueba,
        coincidencias,
        matriz
    )

    total = len(coincidencias)

    precision = (
        correctas / total * 100
        if total > 0 else 0
    )

    ruta_visual = guardar_visualizacion(
        original,
        prueba,
        kp_original,
        kp_prueba,
        coincidencias,
        algoritmo,
        prueba_info["archivo"]
    )

    resultado = {
        "prueba": prueba_info["archivo"],
        "algoritmo": algoritmo,
        "keypoints_original": len(kp_original),
        "keypoints_prueba": len(kp_prueba),
        "coincidencias_lowe": total,
        "coincidencias_correctas": correctas,
        "precision_geometrica_pct": round(precision, 2),
        "tiempo_emparejamiento_ms": round(tiempo_ms, 4),
        "visualizacion": ruta_visual.name
    }

    return resultado


def main():
    DIR_RESULTADOS.mkdir(parents=True, exist_ok=True)

    original = cargar_imagen(
        DIR_REFERENCIA / IMAGEN_ORIGINAL
    )

    resultados = []

    for prueba in PRUEBAS:
        print("\n" + "=" * 60)
        print(f"PRUEBA: {prueba['archivo']}")
        print("=" * 60)

        for algoritmo in ["SIFT", "ORB"]:
            resultado = evaluar_prueba(
                original,
                prueba,
                algoritmo
            )

            resultados.append(resultado)

            print(f"\nAlgoritmo: {algoritmo}")
            print(f"Keypoints originales: {resultado['keypoints_original']}")
            print(f"Keypoints prueba: {resultado['keypoints_prueba']}")
            print(f"Coincidencias Lowe: {resultado['coincidencias_lowe']}")
            print(f"Correctas geométricamente: {resultado['coincidencias_correctas']}")
            print(f"Precisión geométrica: {resultado['precision_geometrica_pct']}%")
            print(f"Tiempo: {resultado['tiempo_emparejamiento_ms']} ms")
            print(f"Visualización: {resultado['visualizacion']}")

    tabla = pd.DataFrame(resultados)

    ruta_csv = DIR_RESULTADOS / "evaluacion_emparejamiento.csv"
    tabla.to_csv(ruta_csv, index=False)

    print("\n" + "=" * 60)
    print("COMPARACIÓN FINAL")
    print("=" * 60)
    print(tabla.to_string(index=False))

    print(f"\nResultados guardados en: {ruta_csv}")


if __name__ == "__main__":
    main()
