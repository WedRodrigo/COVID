import csv
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
# <-- ¡NUEVA IMPLEMENTACIÓN MATEMÁTICA!
from sklearn.preprocessing import StandardScaler
from textblob import TextBlob

# 1. Configuración del archivo de entrada
# Cambia esto por tu palabra clave (ej. Vacuna, Pfizer)
nombreArchivo = "Plandemia"
ruta_archivo = f"Diccionarios/diccionario_Final_{nombreArchivo}.csv"

palabras = []
frecuencias = []
sentimientos = []

# 2. Lectura del diccionario y cálculo de polaridad
print(f"Leyendo diccionario: {ruta_archivo}...")
try:
    with open(ruta_archivo, 'r', errors='ignore') as archivo:
        fileReader = csv.reader(archivo, delimiter=',')
        for fila in fileReader:
            if len(fila) >= 2:
                palabra = fila[0]
                try:
                    freq = int(fila[1])
                except ValueError:
                    continue

                # Usamos TextBlob para obtener la polaridad (-1.0 a 1.0)
                analisis = TextBlob(palabra)
                polaridad = analisis.sentiment.polarity

                palabras.append(palabra)
                frecuencias.append(freq)
                sentimientos.append(polaridad)
except FileNotFoundError:
    print(f"Error: No se encontró el archivo {ruta_archivo}. Revisa la ruta.")
    exit()

# 3. Preparación de la Matriz para K-Means
X = np.column_stack((sentimientos, frecuencias))

if len(X) < 3:
    print("No hay suficientes palabras para agrupar.")
    exit()

# 3.5 ESCALADO DE CARACTERÍSTICAS (Evita que la frecuencia aplaste a la polaridad)
print("Normalizando matemáticamente las escalas (StandardScaler)...")
scaler = StandardScaler()
X_escalada = scaler.fit_transform(X)

# 4. Aplicación del Algoritmo Matemático (K-Means)
print("Aplicando algoritmo de agrupamiento (K-Means) con K=3 en datos normalizados...")
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)

# Entrenamos la máquina con los datos ESCALADOS
etiquetas = kmeans.fit_predict(X_escalada)

# Para la gráfica, necesitamos regresar los centroides a su escala original (frecuencia real)
centroides_originales = scaler.inverse_transform(kmeans.cluster_centers_)

# 5. Visualización Geométrica de los Conjuntos
plt.figure(figsize=(10, 6))

colores = ['red', 'blue', 'green']
for i in range(3):
    # OJO: Graficamos los puntos ORIGINALES (X), pero agrupados con las etiquetas matemáticas
    puntos_cluster = X[etiquetas == i]
    plt.scatter(puntos_cluster[:, 0], puntos_cluster[:, 1],
                s=50, c=colores[i], label=f'Conjunto {i+1}')

# Graficamos los centroides en su escala original
plt.scatter(centroides_originales[:, 0], centroides_originales[:, 1],
            s=200, c='black', marker='X', label='Centroides Matemáticos')

plt.title(f'Agrupación K-Means (Normalizada) de: {nombreArchivo}')
plt.xlabel('Polaridad de Sentimiento (-1.0 a 1.0)')
plt.ylabel('Frecuencia de Aparición Real')
plt.axvline(x=0, color='gray', linestyle='--')
plt.legend()
plt.grid(True)
plt.show()

print("\nCoordenadas de los Centroides (Sentimiento, Frecuencia):")
for i, c in enumerate(centroides_originales):
    print(f"Centroide {i+1}: ({c[0]:.4f}, {c[1]:.2f})")
