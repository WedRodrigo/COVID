import csv
import time
import re
from googletrans import Translator
import nltk
from nltk.corpus import stopwords
import unicodedata

nltk.download('stopwords', quiet=True)
stop_words_sp = set(stopwords.words('spanish'))
stop_words_en = set(stopwords.words('english'))

# Función matemática para Normalización (Borrar acentos y diacríticos)


def normalizar_texto(texto):
    texto = unicodedata.normalize('NFKD', texto).encode(
        'ASCII', 'ignore').decode('utf-8')
    return texto.lower()


# --- CONFIGURACIÓN MAESTRA DE UMBRALES (Poda Estadística) ---
configuracion_palabras = {
    # -- "Plandemia": 10,--#
    # "AstraZeneca": 50,--#
    "Pfizer": 100,
    "Ciencia": 20,
    "Dios": 10,
    "Dosis": 150,
    "Inmunidad": 15,
    "Efectos_Secundarios": 20,
    "Veneno": 5,
    "Esperanza": 20,
    "Experimento": 10,
    "Salvar_Vidas": 5,
    "Vacuna": 500
}

diccionario = []
contador = []
tweets = []

for palabra, limite_actual in configuracion_palabras.items():
    del diccionario[:]
    del contador[:]
    del tweets[:]

    dic = open("Diccionarios/diccionario_Final_" + palabra + ".csv",
               "w", errors='ignore', newline='', encoding='utf-8')

    # Lectura del archivo único generado por la Extracción Determinista
    for i in range(1):
        nombreArchivo = f"Descargas/{palabra}/{palabra}1.csv"
        tweets.append(nombreArchivo)

    print(
        f'\n⚙️ Procesando y normalizando: {palabra} (Umbral de ruido: {limite_actual})')
    for t in tweets:
        try:
            with open(t, errors='ignore', encoding='utf-8') as f:
                r = csv.reader((line.replace('\0', '')
                               for line in f), delimiter=',')
                for fila in r:
                    if len(fila) < 1:
                        continue

                    # 1. Limpieza de Ruido Digital (Regex)
                    texto_original = fila[0].lower()
                    texto_limpio = re.sub(r'http\S+', '', texto_original)
                    texto_limpio = re.sub(r'@\w+', '', texto_limpio)
                    texto_limpio = re.sub(r'[^a-záéíóúñ]', ' ', texto_limpio)

                    # 2. Normalización Matemática y Teoría de Conjuntos
                    for pal in texto_limpio.split():
                        pal_normalizada = normalizar_texto(pal)

                        if len(pal_normalizada) > 3 and pal_normalizada not in stop_words_sp:
                            if pal_normalizada in diccionario:
                                num = diccionario.index(pal_normalizada)
                                contador[num] = contador[num] + 1
                            else:
                                contador.append(1)
                                diccionario.append(pal_normalizada)
        except FileNotFoundError:
            print(f"Advertencia: No se encontró el archivo {t}")

    print(f'🌐 Traduciendo vectores de {palabra} al inglés...')

    traductor = Translator()
    for final in range(len(diccionario)):

        # Poda estadística: Solo pasan las palabras con alta significancia
        if contador[final] >= limite_actual:
            arr = []
            try:
                texto = traductor.translate(
                    text=diccionario[final], dest='en').text
                # Pausa vital para evitar bloqueos del servidor (HTTP 429)
                time.sleep(1)

                texto = normalizar_texto(texto)
                if texto not in stop_words_en:
                    arr.append(texto)
                    arr.append(contador[final])
                    writer = csv.writer(dic)
                    writer.writerow(arr)
            except Exception as e:
                pass

    dic.close()
    print(f'✅ Diccionario {palabra} exportado con éxito.')

print("\n🚀 ¡REDUCCIÓN DE DIMENSIONALIDAD Y TRADUCCIÓN COMPLETADA!")
