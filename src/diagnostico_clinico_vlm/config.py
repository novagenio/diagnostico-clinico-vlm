"""
Configuración general del pipeline de Diagnóstico Clínico VLM.
"""

import os

# Modelo CLIP (sentence-transformers) para embeddings visuales
MODEL_CLIP = "clip-ViT-B-32"

# Modelo de OpenAI para embeddings de texto
OPENAI_MODEL = "text-embedding-3-small"

# Modelo generativo de OpenAI para diagnóstico con IA generativa
GENERATIVE_MODEL = "gpt-4o"
GENERATIVE_TEMPERATURE = 0.3
GENERATIVE_MAX_TOKENS = 1500

# Directorios y archivos
EMBEDDINGS_DIR = os.path.join(os.getcwd(), "embeddings")
EMBEDDINGS_FILE = os.path.join(EMBEDDINGS_DIR, "embeddings.npz")
DATA_CSV = os.path.join(os.getcwd(), "dataset", "labels.csv")
IMAGES_DIR = os.path.join(os.getcwd(), "images")

# Tamaño de imagen para preprocesamiento (coherente con CLIP)
IMG_SIZE = (224, 224)

# Prompt de sistema para el diagnóstico generativo
SYSTEM_PROMPT_DIAGNOSIS = (
    "Eres un asistente de diagnóstico clínico especializado en análisis de imágenes médicas. "
    "Tu rol es ayudar a profesionales de la salud proporcionando análisis preliminares "
    "basados en imágenes médicas y casos similares recuperados de una base de datos clínica.\n\n"
    "IMPORTANTE:\n"
    "- Tus respuestas son orientativas y NO reemplazan el juicio clínico de un especialista.\n"
    "- Siempre recomienda consultar con un profesional médico para confirmar cualquier diagnóstico.\n"
    "- Estructura tu respuesta de forma clara y profesional.\n"
    "- Responde siempre en español."
)
