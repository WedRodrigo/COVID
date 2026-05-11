import csv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from textblob import TextBlob
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

# Configuración visual para que las gráficas se vean "Académicas"
sns.set_theme(style="whitegrid")

archivo_gigante = "covidvaccine.csv"
columna_texto = 9

polaridades = []
longitudes = []
etiquetas = []

print("📊 1. Procesando datos para Estadística Descriptiva...")
try:
    with open(archivo_gigante, 'r', encoding='utf-8', errors='ignore') as f_in:
        lector = csv.reader(f_in)
        next(lector, None)

        # Leemos una muestra representativa (5000 tuits) para generar las gráficas rápido
        for i, fila in enumerate(lector):
            if i >= 5000:
                break
            if len(fila) > columna_texto:
                texto = fila[columna_texto].lower()
                analisis = TextBlob(texto)
                polaridad = analisis.sentiment.polarity

                # Clasificación heurística (Igual que su Fase 1)
                if polaridad < -0.1 or any(tox in texto for tox in ["die", "death", "kill", "autism", "chip", "fake", "poison"]):
                    etiquetas.append("Desinformacion")
                    polaridades.append(polaridad)
                    # Contamos cuántas palabras tiene
                    longitudes.append(len(texto.split()))
                elif polaridad > 0.1:
                    etiquetas.append("Ciencia")
                    polaridades.append(polaridad)
                    longitudes.append(len(texto.split()))

    # Crear un DataFrame para facilitar las gráficas
    df = pd.DataFrame({
        'Sentimiento': polaridades,
        'Longitud_Palabras': longitudes,
        'Clase': etiquetas
    })

    # ==============================================================================
    # 1. ESTADÍSTICA DESCRIPTIVA (Consola)
    # ==============================================================================
    print("\n📝 --- ESTADÍSTICA DESCRIPTIVA (Cópielo a su tesis) ---")
    print(df.groupby('Clase')['Sentimiento'].describe())

    # ==============================================================================
    # 2. DIAGRAMA DE TALLO Y HOJAS (Longitud de los primeros 30 tuits)
    # ==============================================================================
    print("\n🌱 --- DIAGRAMA DE TALLO Y HOJAS (Longitud de Tuits) ---")
    # Python no tiene esto nativo en gráficas, se hace en texto para estadística clásica
    muestra_tallo = sorted(longitudes[:30])
    tallos = {}
    for num in muestra_tallo:
        tallo = num // 10
        hoja = num % 10
        if tallo not in tallos:
            tallos[tallo] = []
        tallos[tallo].append(str(hoja))

    print("Tallo | Hojas (Cada hoja es la longitud de un tuit)")
    print("-" * 30)
    for tallo, hojas in tallos.items():
        print(f"  {tallo:2}  | {' '.join(hojas)}")
    print("*(Ejemplo: Tallo 1 y Hoja 5 = Un tuit de 15 palabras)*")

    # ==============================================================================
    # 3. HISTOGRAMA DE FRECUENCIA (Sentimiento)
    # ==============================================================================
    print("\n📈 3. Generando Histograma de Frecuencia...")
    plt.figure(figsize=(8, 5))
    sns.histplot(data=df, x='Sentimiento', hue='Clase', kde=True, palette={
                 'Ciencia': '#11CAA0', 'Desinformacion': '#E63946'})
    plt.title('Histograma de Frecuencia: Distribución del Sentimiento Social')
    plt.xlabel('Polaridad (-1.0 Tóxico a 1.0 Positivo)')
    plt.ylabel('Frecuencia (Cantidad de Tuits)')
    plt.show()

    # ==============================================================================
    # 4. DIAGRAMA DE CAJAS (Boxplot de Longitud vs Clase)
    # ==============================================================================
    print("📦 4. Generando Diagrama de Cajas (Boxplot)...")
    plt.figure(figsize=(8, 5))
    sns.boxplot(x='Clase', y='Longitud_Palabras', data=df, palette={
                'Ciencia': '#11CAA0', 'Desinformacion': '#E63946'})
    plt.title('Diagrama de Cajas: ¿Qué tuits son más largos?')
    plt.ylabel('Cantidad de Palabras por Tuit')
    plt.show()

    # ==============================================================================
    # 5. GRÁFICA COMPARATIVA DE LOS 3 MODELOS
    # ==============================================================================
    print("🤖 5. Entrenando modelos rápidos para Gráfica Comparativa...")
    vectorizador = CountVectorizer(stop_words='english', min_df=2)
    # Simplificado para la gráfica
    X = vectorizador.fit_transform(df['Sentimiento'].astype(str))
    X_train, X_test, y_train, y_test = train_test_split(
        X, df['Clase'], test_size=0.2, random_state=42)

    # Entrenar los 3 por separado
    nb = MultinomialNB().fit(X_train, y_train)
    lr = LogisticRegression(class_weight='balanced').fit(X_train, y_train)
    mlp = MLPClassifier(hidden_layer_sizes=(10,), max_iter=50).fit(
        X_train, y_train)  # Pequeño para rapidez

    # Obtener métricas
    modelos = ['Naive Bayes', 'Regresión Logística', 'Red Neuronal (MLP)']
    exactitud = [
        accuracy_score(y_test, nb.predict(X_test)),
        accuracy_score(y_test, lr.predict(X_test)),
        accuracy_score(y_test, mlp.predict(X_test))
    ]
    recall = [
        recall_score(y_test, nb.predict(X_test), pos_label="Desinformacion"),
        recall_score(y_test, lr.predict(X_test), pos_label="Desinformacion"),
        recall_score(y_test, mlp.predict(X_test), pos_label="Desinformacion")
    ]

    # Dibujar la comparativa
    x = np.arange(len(modelos))
    ancho = 0.35

    fig, ax = plt.subplots(figsize=(9, 6))
    barras1 = ax.bar(x - ancho/2, [e*100 for e in exactitud],
                     ancho, label='Exactitud Global', color='#005088')
    barras2 = ax.bar(x + ancho/2, [r*100 for r in recall], ancho,
                     label='Sensibilidad (Recall Infodemia)', color='#E63946')

    ax.set_ylabel('Porcentaje de Rendimiento (%)')
    ax.set_title(
        'Comparativa de Modelos de Inteligencia Artificial (Antes del Ensamble)')
    ax.set_xticks(x)
    ax.set_xticklabels(modelos)
    ax.legend(loc='lower right')
    ax.set_ylim(0, 110)

    # Poner numeritos arriba de las barras
    for barras in [barras1, barras2]:
        for barra in barras:
            altura = barra.get_height()
            ax.annotate(f'{altura:.1f}%', xy=(barra.get_x() + barra.get_width() / 2, altura),
                        xytext=(0, 3), textcoords="offset points", ha='center', va='bottom')

    plt.show()
    print("✅ ¡Todas las gráficas generadas exitosamente!")

except FileNotFoundError:
    print("❌ ERROR: No se encontró el archivo covidvaccine.csv")
