import csv
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import CountVectorizer

# ==============================================================================
# SCRIPT DE VISUALIZACIÓN: EL SÚPER DICCIONARIO UNIFICADO
# Este script genera la gráfica oficial para el documento de tesis,
# demostrando cómo se ve el "Bag of Words" de la IA.
# ==============================================================================

archivo_gigante = "covidvaccine.csv"
columna_texto = 9
corpus_tweets = []

print("📊 1. Leyendo los tuits para unificarlos...")
try:
    with open(archivo_gigante, 'r', encoding='utf-8', errors='ignore') as f_in:
        lector = csv.reader(f_in)
        next(lector, None)  # Saltar encabezados
        for fila in lector:
            if len(fila) > columna_texto:
                corpus_tweets.append(fila[columna_texto].lower())

    print(f"✅ Se leyeron {len(corpus_tweets)} tuits.")

    # ==============================================================================
    # LA UNIFICACIÓN: Creando la Matriz Bag of Words
    # ==============================================================================
    print("🧠 2. Aplicando CountVectorizer (Unificando el diccionario)...")
    # Quitamos 'stop_words' para limpiar basura, igual que en la IA
    vectorizador = CountVectorizer(stop_words='english', min_df=5)
    X_total = vectorizador.fit_transform(corpus_tweets)

    # Obtenemos las palabras y sumamos cuántas veces se dijo CADA UNA en todo el corpus
    palabras = vectorizador.get_feature_names_out()
    frecuencias = X_total.sum(axis=0).A1

    # Juntamos palabras y frecuencias, y sacamos el Top 20
    diccionario_unificado = list(zip(palabras, frecuencias))

    # Basura típica de Twitter que CountVectorizer no borra por defecto
    basura_twitter = {'http', 'https', 'amp', 'www', 'com', 'co', 'the'}

    # Filtramos palabras que son puros números, basura corta, o enlaces
    diccionario_limpio = [
        item for item in diccionario_unificado
        if not item[0].isnumeric()
        and len(item[0]) > 2
        and item[0] not in basura_twitter
    ]

    # Ordenamos de mayor a menor y cortamos en el Top 20
    top_20 = sorted(diccionario_limpio, key=lambda x: x[1], reverse=True)[:20]

    # Separar para la gráfica
    palabras_top = [item[0] for item in top_20]
    conteo_top = [item[1] for item in top_20]

    # ==============================================================================
    # DIBUJANDO LA GRÁFICA PARA LA TESIS
    # ==============================================================================
    print("📈 3. Generando gráfica profesional...")
    plt.figure(figsize=(12, 8))
    sns.set_theme(style="whitegrid")

    # Crear gráfico de barras horizontal (para que las palabras se lean bien)
    grafico = sns.barplot(x=conteo_top, y=palabras_top, palette="viridis")

    plt.title('Top 20 Palabras en el Diccionario Unificado (Bag of Words)',
              fontsize=16, fontweight='bold', color='#005088')
    plt.xlabel('Frecuencia Total en el Corpus', fontsize=14)
    plt.ylabel('Términos (Características)', fontsize=14)

    # Poner los números exactos al lado de cada barra
    for i, v in enumerate(conteo_top):
        grafico.text(v + 300, i, f"{v:,}",
                     color='black', va='center', fontsize=10)

    plt.tight_layout()
    print("👉 CIERRA LA VENTANA DE LA GRÁFICA PARA TERMINAR EL PROGRAMA...")
    plt.show()

except FileNotFoundError:
    print(f"❌ ERROR: No se encontró el archivo '{archivo_gigante}'.")
