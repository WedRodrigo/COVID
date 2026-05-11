import os
import csv
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from googletrans import Translator
import warnings
warnings.filterwarnings("ignore")  # Para ocultar advertencias de la librería

# 1. CLASIFICACIÓN SUPERVISADA: Le decimos a la máquina qué es qué
categorias_entrenamiento = {
    # Estos diccionarios le enseñarán cómo se ve la desinformación
    "Plandemia": "Desinformacion_y_Miedo",
    "Veneno": "Desinformacion_y_Miedo",
    "Experimento": "Desinformacion_y_Miedo",
    "Efectos_Secundarios": "Desinformacion_y_Miedo",

    # Estos diccionarios le enseñarán cómo se ve la ciencia y aceptación
    "AstraZeneca": "Ciencia_y_Aceptacion",
    "Pfizer": "Ciencia_y_Aceptacion",
    "Vacuna": "Ciencia_y_Aceptacion",
    "Dosis": "Ciencia_y_Aceptacion",
    "Ciencia": "Ciencia_y_Aceptacion",
    "Esperanza": "Ciencia_y_Aceptacion",
    "Salvar_Vidas": "Ciencia_y_Aceptacion"
}

corpus_entrenamiento = []
etiquetas = []

print("🧠 Iniciando el entrenamiento del modelo Naive Bayes...")

# 2. LECTURA Y CONSTRUCCIÓN DE LA BOLSA DE PALABRAS
for palabra, categoria in categorias_entrenamiento.items():
    ruta = f"Diccionarios/diccionario_Final_{palabra}.csv"
    if os.path.exists(ruta):
        with open(ruta, 'r', encoding='utf-8') as f:
            lector = csv.reader(f)
            texto_categoria = ""
            for fila in lector:
                if len(fila) >= 2:
                    palabra_traducida = fila[0]
                    frecuencia = int(fila[1])
                    # Multiplicamos la palabra por su frecuencia para darle "peso" matemático
                    texto_categoria += f"{palabra_traducida} " * frecuencia

            corpus_entrenamiento.append(texto_categoria)
            etiquetas.append(categoria)

# 3. ENTRENAMIENTO MATEMÁTICO (Teorema de Bayes)
# Convertimos las palabras a una matriz de conteo de tokens
vectorizador = CountVectorizer()
X_train = vectorizador.fit_transform(corpus_entrenamiento)

# Entrenamos el modelo Multinomial Naive Bayes
modelo_nb = MultinomialNB()
modelo_nb.fit(X_train, etiquetas)

print("✅ ¡El modelo ha sido entrenado con éxito con tus diccionarios!")
print("-" * 50)

# 4. INTERFAZ INTERACTIVA PARA PROBAR EL MODELO
traductor = Translator()
print("\n🤖 PRUEBA EL ALGORITMO EN VIVO (Escribe 'salir' para terminar)")

while True:
    tweet_prueba = input("\n📝 Escribe un tweet sobre el COVID-19: ")

    if tweet_prueba.lower() == 'salir':
        print("Cerrando el clasificador...")
        break

    if len(tweet_prueba) < 5:
        print("Escribe un poco más...")
        continue

    print("Analizando probabilidad...")
    try:
        # Traducimos la entrada del usuario al inglés porque el modelo aprendió en inglés
        tweet_ingles = traductor.translate(text=tweet_prueba, dest='en').text

        # Vectorizamos el tweet nuevo y predecimos
        tweet_vectorizado = vectorizador.transform([tweet_ingles])
        prediccion = modelo_nb.predict(tweet_vectorizado)
        probabilidades = modelo_nb.predict_proba(tweet_vectorizado)[0]

        print(f"🎯 RESULTADO DE LA IA: {prediccion[0].upper()}")
        print(f"📊 Seguridad del modelo: {max(probabilidades)*100:.2f}%")

    except Exception as e:
        print("Hubo un error de conexión con el traductor. Intenta de nuevo.")
