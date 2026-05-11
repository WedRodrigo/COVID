import joblib
import json
import numpy as np

print("Abriendo el cerebro de la Inteligencia Artificial...")

try:
    # 1. Cargar los archivos de memoria
    vectorizador = joblib.load("vectorizador.pkl")
    filtro_chi2 = joblib.load("filtro_chi2.pkl")

    # 2. Obtener todas las palabras (aprox 25,000) y sus puntajes
    todas_las_palabras = np.array(vectorizador.get_feature_names_out())
    todos_los_puntajes = filtro_chi2.scores_

    # 3. Obtener solo los índices de las 3,000 palabras que "sobrevivieron" al filtro
    indices_elegidos = filtro_chi2.get_support(indices=True)

    # Filtrar arreglos para quedarnos solo con las ganadoras
    palabras_ganadoras = todas_las_palabras[indices_elegidos]
    puntajes_ganadores = todos_los_puntajes[indices_elegidos]

    # 4. Estructurar los datos para el JSON
    diccionario_ia = []
    for palabra, puntaje in zip(palabras_ganadoras, puntajes_ganadores):
        # Limpiar números y redondear
        score_limpio = float(puntaje) if not np.isnan(puntaje) else 0.0
        diccionario_ia.append({
            "palabra": palabra,
            "peso_toxicidad_chi2": round(score_limpio, 2)
        })

    # 5. Ordenar el diccionario de la palabra más fuerte a la más débil
    diccionario_ia = sorted(
        diccionario_ia, key=lambda x: x['peso_toxicidad_chi2'], reverse=True)

    # 6. Guardar en un archivo JSON bonito y legible
    with open("diccionario_ia_automatico.json", "w", encoding="utf-8") as archivo_json:
        json.dump(diccionario_ia, archivo_json, ensure_ascii=False, indent=4)

    print("¡Éxito! Se ha creado el archivo 'diccionario_ia_automatico.json'.")
    print(f"Total de palabras extraídas: {len(diccionario_ia)}")

except Exception as e:
    print(f"Error al exportar: {e}")
