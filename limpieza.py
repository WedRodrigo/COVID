"""
==========================================================================
 SISTEMA HÍBRIDO DE DETECCIÓN DE INFODEMIA COVID-19
 Minería de Opiniones y Análisis de Sentimientos en Redes Sociales
==========================================================================
 VERSIÓN FINAL: CORREGIDA Y OPTIMIZADA PARA DEFENSA DE TESIS
==========================================================================
"""

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import VotingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.cluster import KMeans
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.feature_extraction.text import CountVectorizer
from textblob import TextBlob
import joblib
import seaborn as sns
import matplotlib.pyplot as plt
import os
import re
import csv
import logging
import warnings
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Modo servidor para no interrumpir con pop-ups

# Herramientas NLP / ML

warnings.filterwarnings("ignore")

# ==============================================================================
# 0. CONFIGURACIÓN DEL SISTEMA
# ==============================================================================
# IMPORTANTE: Cambie a False cuando solo quiera hacer predicciones en vivo.
# Déjelo en True si necesita regenerar las gráficas y reportes para su tesis.
FORZAR_ENTRENAMIENTO = True

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("infodemia")

# ==============================================================================
# 1. DICCIONARIOS Y EXPRESIONES REGULARES LÓGICAS (El parche crítico)
# ==============================================================================
# Se usa \b para indicar "Frontera de palabra". Evita que "die" se active en "studies"
PALABRAS_CONTEXTO = ["vaccine", "covid",
                     "pfizer", "astrazeneca", "virus", "pandemic"]
PALABRAS_TOXICAS = ["die", "death", "kill", "murder",
                    "autism", "chip", "fake", "hoax", "poison", "scam"]

PATRON_CONTEXTO = re.compile(
    r'\b(?:' + '|'.join(PALABRAS_CONTEXTO) + r')\b', re.IGNORECASE)
PATRON_TOXICAS = re.compile(
    r'\b(?:' + '|'.join(PALABRAS_TOXICAS) + r')\b', re.IGNORECASE)

# Vocabularios de Guardrails para inferencia
DESMENTIDAS_CIENCIA = ["stupid", "myth", "hoax", "read", "science",
                       "normal", "safe", "protect", "lie", "fake", "false", "debunked"]
ALERTAS_ROJAS = ["died", "heart attack", "infarct", "rats", "experiment",
                 "sick", "danger", "hospital", "blind", "paralysis", "death", "killed"]

PATRON_DESMENTIDAS = re.compile(
    r'\b(?:' + '|'.join(DESMENTIDAS_CIENCIA) + r')\b', re.IGNORECASE)
PATRON_ALERTAS = re.compile(
    r'\b(?:' + '|'.join(ALERTAS_ROJAS) + r')\b', re.IGNORECASE)


# ==============================================================================
# 2. FUNCIONES BASE (Traducción y Evaluación)
# ==============================================================================
def traducir_tweet(texto: str):
    """Traduce al inglés. Retorna None si falla para no corromper la matriz."""
    try:
        from deep_translator import GoogleTranslator
        traduccion = GoogleTranslator(
            source='auto', target='en').translate(texto)
        return traduccion if traduccion else None
    except Exception as exc:
        log.error(f"Fallo de conexión o traducción: {exc}")
        return None


def evaluar_clasificador_individual(nombre, modelo, X_train, X_test, y_train, y_test):
    """Entrena, evalúa e imprime métricas de un clasificador."""
    log.info(f"Evaluando {nombre}...")
    modelo.fit(X_train, y_train)
    preds = modelo.predict(X_test)

    print(f"\n--- REPORTE: {nombre} ---")
    print(classification_report(y_test, preds,
          target_names=["Ciencia", "Desinformacion"]))

    cm = confusion_matrix(y_test, preds, labels=["Ciencia", "Desinformacion"])
    fig, ax = plt.subplots(figsize=(6, 4))
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[
                           "Ciencia", "Desinfo"]).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Matriz de Confusión — {nombre}")
    safe_name = nombre.replace(" ", "_").replace("(", "").replace(")", "")
    fig.savefig(f"confusion_{safe_name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def predecir(tweet_raw: str, vectorizador, filtro, ensamble) -> dict:
    """Pipeline asíncrono de inferencia."""
    tweet_en = traducir_tweet(tweet_raw)
    if not tweet_en:
        return {"error": "No se pudo procesar/traducir el texto."}

    tweet_en = tweet_en.lower()

    # Proyección Matemática
    X_vec = vectorizador.transform([tweet_en])
    X_opt = filtro.transform(X_vec)

    # Inferencia de IA
    pred_bruta = ensamble.predict(X_opt)[0]
    confianza = float(max(ensamble.predict_proba(X_opt)[0]))

    # Guardrails Lógicos (Post-Procesamiento Determinista)
    pred_final = pred_bruta
    guardrail_nota = None

    if pred_bruta == "Desinformacion" and PATRON_DESMENTIDAS.search(tweet_en):
        pred_final = "Ciencia"
        guardrail_nota = "FP corregido: sarcasmo/desmentida detectada."
    elif pred_bruta == "Ciencia" and PATRON_ALERTAS.search(tweet_en):
        pred_final = "Desinformacion"
        guardrail_nota = "FN corregido: vocabulario de crisis médica detectado."

    return {
        "tweet_traducido": tweet_en,
        "pred_final": pred_final,
        "confianza": round(confianza * 100, 2),
        "guardrail": guardrail_nota
    }


# ==============================================================================
# 3. NÚCLEO DEL PROGRAMA (Gestión de Memoria y Entrenamiento)
# ==============================================================================
ARCHIVOS_MEMORIA = ["vectorizador.pkl",
                    "filtro_chi2.pkl", "ensamble_covid.pkl"]
memoria_existe = all(os.path.exists(f) for f in ARCHIVOS_MEMORIA)

if memoria_existe and not FORZAR_ENTRENAMIENTO:
    log.info("MEMORIA LOCAL DETECTADA. Cargando modelos...")
    vectorizador = joblib.load("vectorizador.pkl")
    filtro_chi2 = joblib.load("filtro_chi2.pkl")
    ensamble_covid = joblib.load("ensamble_covid.pkl")
    log.info("Modelos cargados exitosamente.")

else:
    log.info("Iniciando Fase de Entrenamiento y Extracción de Métricas...")

    # --- FASE 1: INGESTA Y LIMPIEZA CON REGEX ---
    ARCHIVO_CORPUS = "covidvaccine.csv"
    corpus_tweets, etiquetas_y = [], []

    try:
        with open(ARCHIVO_CORPUS, "r", encoding="utf-8", errors="ignore") as f_in:
            lector = csv.reader(f_in)
            next(lector, None)
            for fila in lector:
                if len(fila) <= 9:
                    continue
                texto = fila[9].lower().strip()

                # Descartar tuits sin contexto médico
                if not PATRON_CONTEXTO.search(texto):
                    continue

                # Etiquetado Semántico
                polaridad = TextBlob(texto).sentiment.polarity
                es_toxico = bool(PATRON_TOXICAS.search(texto))

                if polaridad < -0.1 or es_toxico:
                    corpus_tweets.append(texto)
                    etiquetas_y.append("Desinformacion")
                elif polaridad > 0.1 and not es_toxico:
                    corpus_tweets.append(texto)
                    etiquetas_y.append("Ciencia")

    except FileNotFoundError:
        log.error(f"CRÍTICO: No se encontró '{ARCHIVO_CORPUS}'.")
        raise SystemExit(1)

    log.info(
        f"Extracción exitosa: {len(corpus_tweets)} tweets etiquetados limpios.")

    # --- FASE 2: VECTORIZACIÓN LEY DE ZIPF E HEAPS ---
    vectorizador = CountVectorizer(stop_words="english", min_df=5)
    X_total = vectorizador.fit_transform(corpus_tweets)

    # --- FASE 3: REDUCCIÓN DE DIMENSIONALIDAD CHI-CUADRADA ---
    X_train, X_test, y_train, y_test = train_test_split(
        X_total, etiquetas_y, test_size=0.2, random_state=42)
    K_OPTIMO = min(3000, X_train.shape[1])
    filtro_chi2 = SelectKBest(chi2, k=K_OPTIMO)
    X_train_opt = filtro_chi2.fit_transform(X_train, y_train)
    X_test_opt = filtro_chi2.transform(X_test)

    # --- FASE 4: AUDITORÍA INDIVIDUAL DE MODELOS PARA TESIS ---
    # Parámetros estrictos tomados de la arquitectura del documento
    modelo_nb = MultinomialNB(alpha=1.0)
    modelo_lr = LogisticRegression(
        class_weight="balanced", max_iter=1000, random_state=42, solver="lbfgs")
    modelo_rn = MLPClassifier(hidden_layer_sizes=(
        50,), max_iter=20, random_state=42)

    evaluar_clasificador_individual(
        "Naive_Bayes", modelo_nb, X_train_opt, X_test_opt, y_train, y_test)
    evaluar_clasificador_individual(
        "Regresion_Logistica", modelo_lr, X_train_opt, X_test_opt, y_train, y_test)
    evaluar_clasificador_individual(
        "MLP_Red_Neuronal", modelo_rn, X_train_opt, X_test_opt, y_train, y_test)

    # --- FASE 5: ENSAMBLE PONDERADO ---
    log.info("Orquestando Ensamble Ponderado...")
    ensamble_covid = VotingClassifier(
        estimators=[("Bayes", modelo_nb), ("LogReg",
                                           modelo_lr), ("MLP", modelo_rn)],
        voting="soft",
        weights=[1, 3, 2]
    )
    ensamble_covid.fit(X_train_opt, y_train)

    pred_ensamble = ensamble_covid.predict(X_test_opt)
    print("\n========================================================")
    print("  REPORTE CLÍNICO FINAL DEL ENSAMBLE PONDERADO")
    print("========================================================")
    print(classification_report(y_test, pred_ensamble,
          target_names=["Ciencia", "Desinformacion"]))

    # Matriz del ensamble
    cm_ens = confusion_matrix(y_test, pred_ensamble, labels=[
                              "Ciencia", "Desinformacion"])
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm_ens, annot=True, fmt="d", cmap="Reds", xticklabels=[
                "Ciencia", "Desinfo"], yticklabels=["Ciencia", "Desinfo"], ax=ax)
    ax.set_title("Matriz de Confusión — Ensamble Ponderado")
    fig.savefig("confusion_ensamble_FINAL.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # --- FASE 6: SERIALIZACIÓN ---
    joblib.dump(vectorizador, "vectorizador.pkl")
    joblib.dump(filtro_chi2, "filtro_chi2.pkl")
    joblib.dump(ensamble_covid, "ensamble_covid.pkl")
    log.info("Cerebro Matemático Guardado Correctamente.")


# ==============================================================================
# 4. FASE DE INFERENCIA EN VIVO (Despliegue)
# ==============================================================================
print("\n" + "=" * 60)
print("🤖 MOTOR DE EPIDEMIOLOGÍA DIGITAL EN LÍNEA")
print("Escriba 'salir' para terminar la ejecución.")
print("=" * 60)

while True:
    tweet_prueba = input("\n📝 Ingrese un tuit: ").strip()

    if tweet_prueba.lower() == "salir":
        print("Sesión terminada. ¡Éxito en la presentación!")
        break

    if len(tweet_prueba) < 5:
        print("⚠️ Tuit muy corto para auditar.")
        continue

    resultado = predecir(tweet_prueba, vectorizador,
                         filtro_chi2, ensamble_covid)

    if "error" in resultado:
        print(f"❌ Error: {resultado['error']}")
        continue

    print("\n🏆 --- VEREDICTO DEL SISTEMA ---")
    if resultado["guardrail"]:
        print(f"🛡️  [GUARDRAIL ACTIVO]: {resultado['guardrail']}")

    if resultado["pred_final"] == "Ciencia":
        print(
            f"👉 Diagnóstico: ✅ CIENCIA SEGURA ({resultado['confianza']}% de certeza)")
    else:
        print(
            f"👉 Diagnóstico: ❌ DESINFORMACIÓN / PELIGRO ({resultado['confianza']}% de certeza)")
