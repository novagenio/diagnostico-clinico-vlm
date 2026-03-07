"""
Módulo de encoders: CLIP para imágenes y OpenAI para texto.
"""

import numpy as np
import openai
from PIL import Image
from sentence_transformers import SentenceTransformer

from .config import IMG_SIZE, MODEL_CLIP, OPENAI_MODEL


def load_clip_model() -> SentenceTransformer:
    """Carga el modelo CLIP desde sentence-transformers."""
    print("Cargando modelo CLIP:", MODEL_CLIP)
    model = SentenceTransformer(MODEL_CLIP)
    return model


def image_to_embedding(
    model: SentenceTransformer,
    image_path: str,
    resize: tuple[int, int] = IMG_SIZE,
) -> np.ndarray:
    """
    Extrae el embedding visual de una imagen usando el modelo CLIP cargado.
    """
    img = Image.open(image_path).convert("RGB")
    img = img.resize(resize)
    emb = model.encode(img, normalize_embeddings=True)
    return emb.astype("float32")


def text_to_embedding_openai(
    text: str,
    model: str = OPENAI_MODEL,
) -> np.ndarray:
    """
    Llama a la API de OpenAI para obtener un embedding textual normalizado.
    """
    try:
        resp = openai.embeddings.create(model=model, input=text)
        emb = np.array(resp.data[0].embedding, dtype="float32")
        emb = emb / np.linalg.norm(emb)
        return emb
    except Exception as e:
        print("Error en text_to_embedding_openai:", e)
        raise
