"""
Configuración general del pipeline de Diagnóstico Clínico VLM.
"""

import os

# Modelo CLIP (sentence-transformers) para embeddings visuales
MODEL_CLIP = "clip-ViT-B-32"

# Modelo de OpenAI para embeddings de texto
OPENAI_MODEL = "text-embedding-3-small"

# Directorios y archivos
EMBEDDINGS_DIR = os.path.join(os.getcwd(), "embeddings")
EMBEDDINGS_FILE = os.path.join(EMBEDDINGS_DIR, "embeddings.npz")
DATA_CSV = os.path.join(os.getcwd(), "dataset", "labels.csv")
IMAGES_DIR = os.path.join(os.getcwd(), "images")

# Tamaño de imagen para preprocesamiento (coherente con CLIP)
IMG_SIZE = (224, 224)
