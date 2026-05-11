"""
==========================================================================
 SISTEMA DE DETECCIÓN DE INFODEMIA COVID-19 (ESTADO DEL ARTE)
 Arquitectura basada en Transformadores (Fine-Tuning DistilBERT)
==========================================================================
"""

import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset
import evaluate
from textblob import TextBlob
import re
import csv
import logging
import warnings
import json

log = logging.getLogger("infodemia_bert")
log.info("Iniciando Fase 1: Minería de Datos y Etiquetado Autónomo...")


def limpiar_tuit(texto):
    texto = texto.lower()
    texto = re.sub(r'http\S+|www\S+|https\S+', '', texto, flags=re.MULTILINE)
    texto = re.sub(r'\@\w+', '', texto)
    texto = re.sub(r'^rt\s+', '', texto)
    texto = re.sub(r'[^a-záéíóúñ0-9\s.,!?¿¡]', '', texto)
    texto = re.sub(r'\s+', ' ', texto).strip()
    return texto


# 1. TU LEXICÓN EXPERTO (Bolsa de Palabras de Oro)
LEXICON_EXPERTO = {
    "Categoria_1_Infodemia": {
        "score": 10,
        "ngrams": [
            "vaccines kill", "poison injection", "microchip tracking", "fake pandemic", "government control",
            "dna alteration", "sudden death", "depopulation agenda", "big pharma lies", "5g towers",
            "bill gates microchip", "mark of the beast", "experimental jab", "vaccine shedding", "magnetic arm",
            "graphene oxide", "vaccine death", "mass genocide", "plandemic exposed", "covid hoax",
            "scamdemic truth", "fake vaccine", "forced vaccination", "vaccine slavery", "population control",
            "new world order", "globalist agenda", "deep state covid", "fauci lied", "lab leak cover",
            "bioweapon released", "mrna danger", "spike protein damage", "immune system destroyed", "fertile women dying",
            "miscarriage after vaccine", "blood clot vaccine", "athlete collapse vaccine", "died suddenly vaccinated",
            "vaccine injury hidden", "mainstream media lies", "censored doctors speak", "silenced scientists truth",
            "ivermectin cure suppressed", "hydroxychloroquine banned reason", "natural immunity better", "masks dont work",
            "pcr test fraud", "false positive tests", "asymptomatic transmission myth", "lockdown agenda control",
            "never trust cdc", "who is corrupt", "pfizer criminal record", "moderna never approved before",
            "children dont need vaccine", "vaccine passport slavery", "social credit system", "freedom stripped away",
            "resist the vaccine", "wake up sheeple", "do your research", "they want you dead", "follow the money covid",
            "truth they hide", "vaccines cause autism covid", "government killing us slowly", "bill gates depopulation plan",
            "covid vaccine contains poison", "dont trust the jab", "vaccine side effects hidden", "covid created in lab",
            "pandemic was planned", "fauci emails prove lies", "vaccine kills immune system", "children dying from vaccine",
            "booster shot agenda", "infinite boosters planned", "never ending pandemic plan", "covid is the flu",
            "flu renamed covid", "hospitals paid per covid", "death certificates manipulated", "ventilators killed patients",
            "remdesivir is poison", "doctors bribed silence", "nurses speak out truth", "vaers data ignored",
            "adverse events covered up", "myocarditis young men vaccine", "heart inflammation vaccine caused",
            "turbo cancer vaccine link", "prion disease from mrna", "shedding hurts unvaccinated", "unvaccinated blood needed",
            "dont donate vaccinated blood", "detox from vaccine spike", "pine needle tea detox", "nanoparticles in vaccine",
            "quantum dot tattoo plan", "digital id vaccine linked", "agenda 2030 depopulation", "elites avoiding vaccine themselves",
            "politicians got saline shot", "celebrities faking vaccination", "covid app spying us", "contact tracing surveillance tool",
            "quarantine camps coming", "mandatory vaccine coming soon", "no jab no job illegal", "religious exemption denied forced",
            "medical tyranny rising now", "nuremberg code violated covid", "experimental gene therapy not vaccine",
            "mrna changes your dna", "luciferase in vaccine glow", "satanic vaccine ingredients exposed"
        ]
    },
    "Categoria_2_Ciencia": {
        "score": -10,
        "ngrams": [
            "covid is dangerous", "vaccines save lives", "clinical trials", "severe symptoms", "herd immunity",
            "mrna vaccine", "intensive care", "peer reviewed study", "randomized controlled trial", "vaccine efficacy rate",
            "booster dose recommended", "fully vaccinated protection", "antibody response measured", "neutralizing antibodies produced",
            "t cell immunity", "b cell memory", "spike protein target", "immune response generated", "double blind study",
            "placebo controlled trial", "statistical significance found", "confidence interval reported", "hospitalization rates lower",
            "reduced mortality rate", "severe disease prevented", "long covid symptoms", "post covid syndrome",
            "organ damage documented", "lung scarring reported", "neurological complications covid", "icu admission reduced",
            "mechanical ventilation required", "oxygen saturation dropped", "cytokine storm described", "inflammatory response triggered",
            "coagulopathy associated covid", "pulmonary embolism risk", "myocarditis incidence rare", "benefit risk analysis",
            "adverse events monitored", "safety surveillance ongoing", "vaers data monitored", "cdc recommends vaccination",
            "who guidelines followed", "fda approved vaccine", "ema authorization granted", "phase three trial",
            "efficacy against variants", "delta variant severity", "omicron variant milder", "breakthrough infection possible",
            "waning immunity observed", "third dose effectiveness", "bivalent booster recommended", "vulnerable populations protected",
            "elderly mortality risk", "comorbidities increase risk", "diabetes covid risk", "obesity severe covid",
            "immunocompromised patients need", "children rare severe", "mask efficacy proven", "n95 respirator effective",
            "ventilation reduces transmission", "aerosol transmission confirmed", "social distancing effective", "hand hygiene critical",
            "contact tracing effective", "quarantine period recommended", "isolation protocol followed", "test and trace",
            "rapid antigen test", "pcr gold standard", "sensitivity specificity reported", "false negative rate",
            "incubation period days", "reproductive number calculated", "basic reproduction rate", "epidemic curve flattened",
            "non pharmaceutical interventions", "public health measures", "epidemiological data shows", "seroprevalence study conducted",
            "population immunity increasing", "global vaccination campaign", "dose schedule completed", "two dose series",
            "single dose johnson", "pfizer biontech efficacy", "moderna vaccine results", "astrazeneca efficacy data",
            "sinovac clinical results", "covaxin trial data", "novavax protein subunit", "vaccine platform technology",
            "lipid nanoparticle delivery", "mrna stability improved", "cold chain requirements", "healthcare worker priority",
            "rollout phase completed", "global equity access", "covax initiative progress", "doses administered globally",
            "billions vaccinated safely", "scientific consensus supports", "evidence based medicine", "systematic review confirms",
            "meta analysis shows", "real world evidence", "observational study data", "cohort study results",
            "case control study", "vaccine prevented hospitalizations", "deaths averted vaccination", "covid deaths",
            "virus deaths",
            "dangerous virus",
            "fatal disease",
            "covid kills"
        ]
    }
}

# Raíces de respaldo por si el tuit no tiene la frase exacta de tu JSON
RAICES_INFODEMIA = ["chip", "fake", "hoax", "poison", "scam", "autism", "sheep",
                    "kill", "die", "death", "experimental", "dna", "magnet", "agenda", "control", "lie"]
RAICES_CIENCIA = ["clinical", "trial", "efficacy", "symptoms", "severe", "protect", "save",
                  "hospital", "doctor", "research", "study", "evidence", "risk", "dose", "dangerous", "fatal"]


PALABRAS_NEGACION = ["no", "not", "ridiculous",
                     "stupid", "stop", "myth", "lie", "false"]


def evaluar_tuit_inteligente(texto_limpio):
    score = 0

    # 1. Revisar N-gramas de Ciencia
    for ngram in LEXICON_EXPERTO["Categoria_2_Ciencia"]["ngrams"]:
        if re.search(r'\b' + re.escape(ngram) + r'\b', texto_limpio):
            score -= 10

    # 2. Revisar N-gramas de Infodemia CON detector de negación
    for ngram in LEXICON_EXPERTO["Categoria_1_Infodemia"]["ngrams"]:
        if re.search(r'\b' + re.escape(ngram) + r'\b', texto_limpio):
            # Verificamos si hay palabras de negación en el mismo tuit
            hay_negacion = any(
                neg in texto_limpio for neg in PALABRAS_NEGACION)

            if hay_negacion:
                score -= 5  # Está desmintiendo el mito (Ciencia)
            else:
                score += 10  # Es infodemia real

    # 3. Decisiones (Con tolerancia a la zona neutral)
    if score >= 10:
        return 1  # Desinformación dura
    elif score <= -5:
        return 0  # Ciencia / Desmentida

    # 4. Manejo de quejas y neutralidad (El Ruido del K-Means)
    polaridad = TextBlob(texto_limpio).sentiment.polarity
    if score == 0:
        if polaridad < -0.5:
            # Si es muy negativo pero no tiene palabras tóxicas (ej. "estoy harto y cansado")
            # Lo marcamos como 0 (Seguro) para que BERT no censure quejas ciudadanas.
            return 0

    return -1  # Descartar ambiguos


# 3. EXTRACCIÓN Y BALANCEO ESTRICTO
ARCHIVO_CORPUS = "/content/drive/MyDrive/covidvaccine.csv"
textos_ciencia = []
textos_desinfo = []

try:
    with open(ARCHIVO_CORPUS, "r", encoding="utf-8", errors="ignore") as f_in:
        lector = csv.reader(f_in)
        next(lector, None)

        for fila in lector:
            if len(fila) <= 9:
                continue

            texto_limpio = limpiar_tuit(fila[9])
            if len(texto_limpio) < 5:
                continue

            etiqueta = evaluar_tuit_inteligente(texto_limpio)

            if etiqueta == 1:
                textos_desinfo.append(texto_limpio)
            elif etiqueta == 0:
                textos_ciencia.append(texto_limpio)

            # Extraemos 5000 de cada uno para tener un volumen fuerte
            if len(textos_ciencia) >= 5000 and len(textos_desinfo) >= 5000:
                break

except FileNotFoundError:
    log.error(f"Sube el archivo '{ARCHIVO_CORPUS}' a Colab.")
    raise SystemExit(1)

min_longitud = min(len(textos_ciencia), len(textos_desinfo))
textos_ciencia = textos_ciencia[:min_longitud]
textos_desinfo = textos_desinfo[:min_longitud]

log.info(
    f"✅ Dataset Minado Exitosamente: {min_longitud} tuits de Ciencia/Neutrales y {min_longitud} de Desinformación.")

textos = textos_ciencia + textos_desinfo
etiquetas = [0] * min_longitud + [1] * min_longitud

df = pd.DataFrame({"text": textos, "label": etiquetas})
dataset = Dataset.from_pandas(
    df.sample(frac=1, random_state=42).reset_index(drop=True))
dataset = dataset.train_test_split(test_size=0.2, seed=42)


# ==============================================================================
# 2. TOKENIZACIÓN BIDIRECCIONAL (Sustituye a TF-IDF y Zipf)
# ==============================================================================
log.info("Descargando Tokenizador de DistilBERT...")
# DistilBERT es una versión ligera y rápida de BERT (Google)
nombre_modelo = "distilbert-base-uncased"
tokenizador = AutoTokenizer.from_pretrained(nombre_modelo)


def tokenizar_funcion(ejemplos):
    # Trunca tuits largos y rellena los cortos creando una matriz perfecta
    return tokenizador(ejemplos["text"], padding="max_length", truncation=True, max_length=128)


log.info("Tokenizando el corpus...")
dataset_tokenizado = dataset.map(tokenizar_funcion, batched=True)

# ==============================================================================
# 3. ENTRENAMIENTO DEL TRANSFORMER (Fine-Tuning)
# ==============================================================================
log.info("Descargando la Red Neuronal Pre-entrenada...")
modelo = AutoModelForSequenceClassification.from_pretrained(
    nombre_modelo, num_labels=2)

# Métrica de evaluación orientada al Recall (tu justificación ética)
metrica_recall = evaluate.load("recall")
metrica_accuracy = evaluate.load("accuracy")


def calcular_metricas(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    # Calculamos Recall para la clase 1 (Desinformación)
    recall = metrica_recall.compute(
        predictions=predictions, references=labels, pos_label=1)["recall"]
    acc = metrica_accuracy.compute(
        predictions=predictions, references=labels)["accuracy"]
    return {"accuracy": acc, "recall_desinformacion": recall}


# Argumentos de entrenamiento optimizados para Colab
argumentos_entrenamiento = TrainingArguments(
    output_dir="./resultados_infodemia",
    eval_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=3,  # 3 pasadas al dataset completo
    weight_decay=0.01,
    logging_dir='./logs',
    logging_steps=100,
)

entrenador = Trainer(
    model=modelo,
    args=argumentos_entrenamiento,
    train_dataset=dataset_tokenizado["train"],
    eval_dataset=dataset_tokenizado["test"],
    compute_metrics=calcular_metricas,
)

log.info("¡Iniciando Entrenamiento en GPU! Esto tomará unos minutos...")
entrenador.train()

# ==============================================================================
# 4. GUARDADO DEL CEREBRO MATEMÁTICO
# ==============================================================================
log.info("Guardando modelo en directorio local 'modelo_bert_infodemia'...")
entrenador.save_model("./modelo_bert_infodemia")
tokenizador.save_pretrained("./modelo_bert_infodemia")
log.info("Entrenamiento finalizado exitosamente.")
