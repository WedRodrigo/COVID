import os
import csv
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.neural_network import MLPClassifier
from googletrans import Translator
import warnings
warnings.filterwarnings("ignore")

# 1. Definimos las etiquetas de entrenamiento
categorias_entrenamiento = {
    "Plandemia": "Desinformacion_y_Miedo",
    "Veneno": "Desinformacion_y_Miedo",
    "Experimento": "Desinformacion_y_Miedo",
    "Efectos_Secundarios": "Desinformacion_y_Miedo",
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

print("⚙️ Construyendo el espacio vectorial a partir de diccionarios...")

# 2. Lectura de Diccionarios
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
                    texto_categoria += f"{palabra_traducida} " * frecuencia

            if texto_categoria.strip():
                corpus_entrenamiento.append(texto_categoria)
                etiquetas.append(categoria)

if not corpus_entrenamiento:
    print("Error: No se encontraron datos en las carpetas. Revisa tus diccionarios.")
    exit()

# 3. Vectorización Matemática y División Train/Test (80% - 20%)
vectorizador = CountVectorizer()
X_total = vectorizador.fit_transform(corpus_entrenamiento)

# Separamos los datos para evaluar el modelo matemáticamente (como pide el libro de Duda)
X_train, X_test, y_train, y_test = train_test_split(
    X_total, etiquetas, test_size=0.2, random_state=42)

print("\n==========================================================")
print("Fase de Entrenamiento y Evaluación de Modelos")
print("==========================================================")

# --- MODELO 1: NAIVE BAYES ---
print("🧠 1. Entrenando Naive Bayes (Probabilidad Condicional)...")
modelo_nb = MultinomialNB()
modelo_nb.fit(X_train, y_train)

# --- MODELO 2: SVM ---
print("🗡️  2. Entrenando Máquina de Soporte Vectorial (Hiperplano Óptimo)...")
modelo_svm = LinearSVC(random_state=42)
modelo_svm.fit(X_train, y_train)

# --- MODELO 3: RED NEURONAL (MLP) ---
print("🕸️  3. Entrenando Red Neuronal (Perceptrón Multicapa)...")
modelo_rn = MLPClassifier(hidden_layer_sizes=(50,),
                          max_iter=20, random_state=42)
modelo_rn.fit(X_train, y_train)

# Evaluar el modelo principal (NB) para la consola
predicciones_test = modelo_nb.predict(X_test)
print("\n📊 Reporte de Clasificación (Evaluación con el 20% de datos ocultos):")
print(classification_report(y_test, predicciones_test, zero_division=0))
print("==========================================================\n")

# 5. INTERFAZ DE PRUEBA EN VIVO
traductor = Translator()
print("🤖 PRUEBA LOS 3 ALGORITMOS EN VIVO (Escribe 'salir' para terminar)")

while True:
    tweet_prueba = input("\n📝 Escribe un tweet sobre el COVID-19: ")

    if tweet_prueba.lower() == 'salir':
        break

    if len(tweet_prueba) < 5:
        print("Escribe un poco más...")
        continue

    try:
        print("Traduciendo y vectorizando...")
        tweet_ingles = traductor.translate(text=tweet_prueba, dest='en').text
        tweet_vectorizado = vectorizador.transform([tweet_ingles])

        # Predicciones
        pred_nb = modelo_nb.predict(tweet_vectorizado)[0]
        prob_nb = modelo_nb.predict_proba(tweet_vectorizado)[0]
        pred_svm = modelo_svm.predict(tweet_vectorizado)[0]
        pred_rn = modelo_rn.predict(tweet_vectorizado)[0]

        print("\n🏆 --- VEREDICTO DE LA INTELIGENCIA ARTIFICIAL ---")
        print(
            f"👉 Naive Bayes (Probabilidad) opina: {pred_nb.upper()} ({max(prob_nb)*100:.1f}% seguridad)")
        print(f"👉 Máquina SVM (Geometría) opina:    {pred_svm.upper()}")
        print(f"👉 Red Neuronal (Pesos) opina:       {pred_rn.upper()}")

    except Exception as e:
        print("Hubo un error de conexión con el traductor. Intenta de nuevo.")
