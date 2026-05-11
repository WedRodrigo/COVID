import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import joblib
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import re
import warnings

warnings.filterwarnings("ignore")

print("Iniciando generación de gráficos para el reporte...")

# ==========================================
# 1. GENERAR NUBES DE PALABRAS (WORDCLOUDS)
# ==========================================
print("Generando Nubes de Palabras...")
try:
    df = pd.read_csv('covidvaccine.csv', on_bad_lines='skip', engine='python')
    textos = df.iloc[:, 9].dropna().astype(str)

    # Simulación rápida de etiquetado para separar nubes (Ciencia vs Desinformacion)
    toxicas = ["die", "death", "kill", "autism",
               "chip", "fake", "hoax", "poison"]
    ciencia = ["trial", "safe", "protect", "clinical", "hospital", "doctor"]

    texto_infodemia = " ".join(
        [t for t in textos if any(x in t.lower() for x in toxicas)])
    texto_ciencia = " ".join(
        [t for t in textos if any(x in t.lower() for x in ciencia)])

    # Nube Infodemia (Roja)
    wc_info = WordCloud(width=800, height=400, background_color='black',
                        colormap='Reds').generate(texto_infodemia)
    plt.figure(figsize=(10, 5))
    plt.imshow(wc_info, interpolation='bilinear')
    plt.axis('off')
    plt.title("Lexicón Visual: Desinformación", fontsize=16, color='red')
    plt.savefig("Wordcloud_Infodemia.png", bbox_inches='tight')
    plt.close()

    # Nube Ciencia (Azul)
    wc_cien = WordCloud(width=800, height=400, background_color='white',
                        colormap='Blues').generate(texto_ciencia)
    plt.figure(figsize=(10, 5))
    plt.imshow(wc_cien, interpolation='bilinear')
    plt.axis('off')
    plt.title("Lexicón Visual: Ciencia Segura", fontsize=16, color='blue')
    plt.savefig("Wordcloud_Ciencia.png", bbox_inches='tight')
    plt.close()
except Exception as e:
    print(f"Error al generar Nubes: {e}")

# ==========================================
# 2. GRÁFICO TOP 20 CHI-CUADRADA
# ==========================================
print("Generando Gráfico Chi-Cuadrada...")
try:
    vectorizador = joblib.load("vectorizador.pkl")
    filtro_chi2 = joblib.load("filtro_chi2.pkl")

    # Extraer nombres de las palabras y sus puntajes
    vocabulario = np.array(vectorizador.get_feature_names_out())
    puntajes = filtro_chi2.scores_
    indices_top_20 = np.argsort(puntajes)[-20:]

    palabras_top = vocabulario[indices_top_20]
    puntajes_top = puntajes[indices_top_20]

    plt.figure(figsize=(10, 8))
    sns.barplot(x=puntajes_top, y=palabras_top, palette="viridis")
    plt.title(
        "Top 20 Palabras con Mayor Poder Predictivo (Estadístico Chi-Cuadrada)")
    plt.xlabel("Puntaje Chi-Cuadrada")
    plt.ylabel("N-gramas / Características")
    plt.savefig("Grafico_Chi_Cuadrada.png", bbox_inches='tight')
    plt.close()
except Exception as e:
    print("No se encontraron los .pkl o hubo un error para Chi-Cuadrada. Asegúrate de correr limpieza.py primero.")

# ==========================================
# 3. K-MEANS SCATTER PLOT (LA "ZONA GRIS")
# ==========================================
print("Generando Gráfico de Dispersión K-Means (PCA)...")
try:
    vectorizador = joblib.load("vectorizador.pkl")
    # Tomar una muestra representativa aleatoria para graficar sin desbordar memoria
    textos_muestra = textos.sample(n=2000, random_state=42)
    matriz_muestra = vectorizador.transform(textos_muestra)

    # Reducir a 2 dimensiones para poder graficar (PCA)
    pca = PCA(n_components=2)
    datos_2d = pca.fit_transform(matriz_muestra.toarray())

    # Aplicar K-Means con K=3 para demostrar la "Zona Gris"
    kmeans = KMeans(n_clusters=3, random_state=42)
    clusters = kmeans.fit_predict(matriz_muestra)

    plt.figure(figsize=(10, 7))
    sns.scatterplot(x=datos_2d[:, 0], y=datos_2d[:, 1], hue=clusters, palette=[
                    'red', 'gray', 'blue'], alpha=0.6)
    plt.title(
        "Agrupamiento No Supervisado (K-Means K=3)\nDemostración de la Zona Gris")
    plt.xlabel("Componente Principal 1")
    plt.ylabel("Componente Principal 2")

    # Renombrar leyenda
    handles, labels = plt.gca().get_legend_handles_labels()
    plt.legend(handles, ['Desinformación',
               'Zona Gris (Ruido)', 'Ciencia Segura'])
    plt.savefig("Grafico_KMeans_ZonaGris.png", bbox_inches='tight')
    plt.close()
except Exception as e:
    print(f"Error generando K-Means: {e}")

print("¡Listo! Las gráficas han sido guardadas en la carpeta actual.")
