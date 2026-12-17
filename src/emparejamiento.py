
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
UMBRAL_RANSAC = 3.0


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


def emparejar(
    descriptores_originales,
    descriptores_prueba,
    algoritmo
):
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


def aplicar_ransac(
    keypoints_originales,
    keypoints_prueba,
    coincidencias
):
    """
    Estima una transformación geométrica mediante RANSAC.
    Devuelve las coincidencias consideradas inliers.
    """

    if len(coincidencias) < 3:
        return [], None

    puntos_originales = np.float32([
        keypoints_originales[m.queryIdx].pt
        for m in coincidencias
    ]).reshape(-1, 1, 2)

    puntos_prueba = np.float32([
        keypoints_prueba[m.trainIdx].pt
        for m in coincidencias
    ]).reshape(-1, 1, 2)

    matriz_estimada, mascara = cv2.estimateAffinePartial2D(
        puntos_originales,
        puntos_prueba,
        method=cv2.RANSAC,
        ransacReprojThreshold=UMBRAL_RANSAC,
        maxIters=2000,
        confidence=0.99,
        refineIters=10
    )

    if mascara is None:
        return [], matriz_estimada

    coincidencias_ransac = [
        coincidencias[i]
        for i in range(len(coincidencias))
        if mascara[i][0] == 1
    ]

    return coincidencias_ransac, matriz_estimada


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
    nombre_prueba,
    tipo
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
        f"coincidencias_{tipo}_{algoritmo.lower()}_"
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

    # 1. Emparejamiento mediante Lowe
    inicio = time.perf_counter()

    coincidencias_lowe = emparejar(
        desc_original,
        desc_prueba,
        algoritmo
    )

    tiempo_lowe = (
        time.perf_counter() - inicio
    ) * 1000

    # 2. Filtrado geométrico mediante RANSAC
    inicio = time.perf_counter()

    coincidencias_ransac, matriz_ransac = aplicar_ransac(
        kp_original,
        kp_prueba,
        coincidencias_lowe
    )

    tiempo_ransac = (
        time.perf_counter() - inicio
    ) * 1000

    # 3. Transformación original conocida
    matriz_real = crear_transformacion(
        original,
        prueba_info["angulo"],
        prueba_info["escala"]
    )

    # 4. Evaluación de Lowe contra la transformación conocida
    correctas_lowe = evaluar_geometria(
        kp_original,
        kp_prueba,
        coincidencias_lowe,
        matriz_real
    )

    # 5. Evaluación de RANSAC contra la transformación conocida
    correctas_ransac = evaluar_geometria(
        kp_original,
        kp_prueba,
        coincidencias_ransac,
        matriz_real
    )

    total_lowe = len(coincidencias_lowe)
    total_ransac = len(coincidencias_ransac)

    precision_lowe = (
        correctas_lowe / total_lowe * 100
        if total_lowe > 0 else 0
    )

    precision_ransac = (
        correctas_ransac / total_ransac * 100
        if total_ransac > 0 else 0
    )

    porcentaje_inliers = (
        total_ransac / total_lowe * 100
        if total_lowe > 0 else 0
    )

    # 6. Guardar visualización de Lowe
    ruta_lowe = guardar_visualizacion(
        original,
        prueba,
        kp_original,
        kp_prueba,
        coincidencias_lowe,
        algoritmo,
        prueba_info["archivo"],
        "lowe"
    )

    # 7. Guardar visualización de RANSAC
    ruta_ransac = guardar_visualizacion(
        original,
        prueba,
        kp_original,
        kp_prueba,
        coincidencias_ransac,
        algoritmo,
        prueba_info["archivo"],
        "ransac"
    )

    resultado = {
        "prueba": prueba_info["archivo"],
        "algoritmo": algoritmo,
        "keypoints_original": len(kp_original),
        "keypoints_prueba": len(kp_prueba),
        "coincidencias_lowe": total_lowe,
        "correctas_lowe": correctas_lowe,
        "precision_lowe_pct": round(precision_lowe, 2),
        "coincidencias_ransac": total_ransac,
        "correctas_ransac": correctas_ransac,
        "precision_ransac_pct": round(precision_ransac, 2),
        "inliers_ransac_pct": round(porcentaje_inliers, 2),
        "tiempo_lowe_ms": round(tiempo_lowe, 4),
        "tiempo_ransac_ms": round(tiempo_ransac, 4),
        "visualizacion_lowe": ruta_lowe.name,
        "visualizacion_ransac": ruta_ransac.name
    }

    return resultado


def main():

    DIR_RESULTADOS.mkdir(parents=True, exist_ok=True)

    original = cargar_imagen(
        DIR_REFERENCIA / IMAGEN_ORIGINAL
    )

    resultados = []

    for prueba in PRUEBAS:

        print("\n" + "=" * 65)
        print(f"PRUEBA: {prueba['archivo']}")
        print("=" * 65)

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

            print("\n--- FILTRO DE LOWE ---")
            print(f"Coincidencias: {resultado['coincidencias_lowe']}")
            print(f"Correctas: {resultado['correctas_lowe']}")
            print(f"Precisión geométrica: {resultado['precision_lowe_pct']}%")
            print(f"Tiempo: {resultado['tiempo_lowe_ms']} ms")

            print("\n--- RANSAC ---")
            print(f"Inliers: {resultado['coincidencias_ransac']}")
            print(f"Correctas: {resultado['correctas_ransac']}")
            print(f"Precisión geométrica: {resultado['precision_ransac_pct']}%")
            print(f"Porcentaje de inliers: {resultado['inliers_ransac_pct']}%")
            print(f"Tiempo: {resultado['tiempo_ransac_ms']} ms")

            print("\nVisualizaciones:")
            print(resultado["visualizacion_lowe"])
            print(resultado["visualizacion_ransac"])

    tabla = pd.DataFrame(resultados)

    ruta_csv = (
        DIR_RESULTADOS / "evaluacion_emparejamiento_ransac.csv"
    )

    tabla.to_csv(ruta_csv, index=False)

    print("\n" + "=" * 65)
    print("COMPARACIÓN FINAL")
    print("=" * 65)

    columnas = [
        "prueba",
        "algoritmo",
        "coincidencias_lowe",
        "precision_lowe_pct",
        "coincidencias_ransac",
        "precision_ransac_pct",
        "tiempo_lowe_ms",
        "tiempo_ransac_ms"
    ]

    print(tabla[columnas].to_string(index=False))

    print(f"\nResultados guardados en: {ruta_csv}")


if __name__ == "__main__":
    main()
