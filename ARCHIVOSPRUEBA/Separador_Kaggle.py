import csv
import os
import re

archivo_gigante = "covidvaccine.csv"
columna_texto = 9  # La Columna J de tu Excel

mapeo_palabras = {
    "plandemic": "Plandemia",
    "astrazeneca": "AstraZeneca",
    "vaccine": "Vacuna",
    "pfizer": "Pfizer",
    "science": "Ciencia",
    "god": "Dios",
    "dose": "Dosis",
    "immunity": "Inmunidad",
    "side effects": "Efectos_Secundarios",
    "poison": "Veneno",
    "hope": "Esperanza",
    "experiment": "Experimento",
    "save lives": "Salvar_Vidas"
}

print("⚙️ Analizando el dataset masivo usando Extracción Determinista (Regex)...")

for palabra_ingles, carpeta_espanol in mapeo_palabras.items():
    ruta_carpeta = f"Descargas/{carpeta_espanol}"
    if not os.path.exists(ruta_carpeta):
        os.makedirs(ruta_carpeta)

    tweets_encontrados = []

    # Compilamos el patrón matemático: \b significa "límite de palabra" (word boundary)
    # Así buscamos "hope" como palabra exacta, ignorando "hopeless"
    patron_busqueda = re.compile(rf"\b{palabra_ingles}\b", re.IGNORECASE)

    with open(archivo_gigante, 'r', encoding='utf-8', errors='ignore') as f_in:
        lector = csv.reader(f_in)
        for fila in lector:
            if len(fila) > columna_texto:
                texto = fila[columna_texto]

                # Búsqueda exacta usando la expresión regular
                if patron_busqueda.search(texto):
                    tweets_encontrados.append([texto])

    ruta_archivo = f"{ruta_carpeta}/{carpeta_espanol}1.csv"
    with open(ruta_archivo, 'w', newline='', encoding='utf-8') as f_out:
        escritor = csv.writer(f_out)
        escritor.writerows(tweets_encontrados)

    print(
        f"✅ {carpeta_espanol}: Se filtraron {len(tweets_encontrados)} tweets exactos.")

print("\n🚀 ¡Extracción masiva purificada completada!")
