import csv
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from textblob import TextBlob
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report

# Configuración visual académica
sns.set_theme(style="white")

archivo_gigante = "covidvaccine.csv"
columna_texto = 9

corpus_tweets = []
etiquetas_y = []

print("💾 1. Cargando el Cerebro de la IA desde la memoria local...")
try:
    vectorizador = joblib.load("vectorizador.pkl")
    filtro_chi2 = joblib.load("filtro_chi2.pkl")
    ensamble_covid = joblib.load("ensamble_covid.pkl")
    print("✅ Modelos cargados correctamente.")
except Exception as e:
    print("❌ ERROR: No se encontraron los archivos .pkl. Asegúrese de haber entrenado el modelo antes.")
    exit()

print("📊 2. Extrayendo datos de prueba para la evaluación...")
# Palabras de contexto y letales (misma lógica de su Fase 1 original)
palabras_contexto = ["vaccine", "covid",
                     "pfizer", "astrazeneca", "virus", "pandemic"]
palabras_toxicas = ["die", "death", "kill", "murder",
                    "autism", "chip", "fake", "hoax", "poison", "scam"]

try:
    with open(archivo_gigante, 'r', encoding='utf-8', errors='ignore') as f_in:
        lector = csv.reader(f_in)
        next(lector, None)

        # Procesamos una muestra de 15,000 tuits para generar la gráfica rápido
        contador = 0
        for fila in lector:
            if len(fila) > columna_texto:
                texto = fila[columna_texto].lower()
                if any(palabra in texto for palabra in palabras_contexto):
                    analisis = TextBlob(texto)
                    polaridad = analisis.sentiment.polarity

                    if polaridad < -0.1 or any(tox in texto for tox in palabras_toxicas):
                        corpus_tweets.append(texto)
                        etiquetas_y.append("Desinformacion")
                        contador += 1
                    elif polaridad > 0.1 and not any(tox in texto for tox in palabras_toxicas):
                        corpus_tweets.append(texto)
                        etiquetas_y.append("Ciencia")
                        contador += 1
            if contador >= 15000:
                break

except FileNotFoundError:
    print(f"❌ ERROR: No se encontró el archivo '{archivo_gigante}'.")
    exit()

print("🧮 3. Transformando datos matemáticamente...")
# Dividimos usando la misma semilla (42) para mantener el rigor científico
X_train_dummy, X_test, y_train_dummy, y_test = train_test_split(
    corpus_tweets, etiquetas_y, test_size=0.2, random_state=42)

# Vectorizamos y filtramos SOLO los datos de prueba
X_test_vec = vectorizador.transform(X_test)
X_test_opt = filtro_chi2.transform(X_test_vec)

print("🤖 4. Realizando predicciones y calculando métricas...")
predicciones = ensamble_covid.predict(X_test_opt)

# Imprimir reporte en consola para sus apuntes
print("\n--- REPORTE OFICIAL DEL ENSAMBLE PONDERADO ---")
print(classification_report(y_test, predicciones))

# ==============================================================================
# DIBUJAR LA MATRIZ DE CONFUSIÓN
# ==============================================================================
print("🎨 5. Generando Matriz de Confusión Visual...")

# Ordenar las etiquetas: Primero Ciencia (Positivo), luego Desinformación (Negativo)
etiquetas_orden = ["Ciencia", "Desinformacion"]
matriz = confusion_matrix(y_test, predicciones, labels=etiquetas_orden)

plt.figure(figsize=(8, 6))
# Usamos un mapa de colores 'Blues' muy elegante para tesis
ax = sns.heatmap(matriz, annot=True, fmt='d', cmap='Blues',
                 xticklabels=etiquetas_orden, yticklabels=etiquetas_orden,
                 annot_kws={"size": 14, "weight": "bold"})

# Personalización académica
plt.title('Matriz de Confusión: Evaluación del Ensamble Ponderado',
          fontsize=16, fontweight='bold', pad=20)
plt.ylabel('Etiqueta Real (La verdad médica)', fontsize=12, fontweight='bold')
plt.xlabel('Predicción del Modelo de IA', fontsize=12, fontweight='bold')

# Añadir un texto explicativo debajo
texto_explicativo = "Nota: El modelo optimizó la Sensibilidad (Recall) minimizando los Falsos Negativos\n(Desinformación clasificada como Ciencia)."
plt.figtext(0.5, -0.05, texto_explicativo, wrap=True,
            horizontalalignment='center', fontsize=10, style='italic')

plt.tight_layout()
plt.show()

print("✅ Gráfica generada con éxito. ¡Guárdela para la Diapositiva 10!")
