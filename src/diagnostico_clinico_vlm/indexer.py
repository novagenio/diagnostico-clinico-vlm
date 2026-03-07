"""
Módulo de indexación: construcción de índice FAISS y guardado/carga de embeddings.
"""

import json
import os

import faiss
import numpy as np
import pandas as pd
from tqdm import tqdm

from .config import EMBEDDINGS_DIR, EMBEDDINGS_FILE
from .encoders import image_to_embedding, text_to_embedding_openai


def build_and_save_embeddings(
    df: pd.DataFrame,
    clip_model: object,
    save_path: str = EMBEDDINGS_FILE,
) -> tuple[np.ndarray, np.ndarray, list[str], list[dict]]:
    """
    Recorre el DataFrame de pares, extrae embeddings visuales y textuales,
    y guarda todo en un archivo .npz comprimido.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    image_embs: list[np.ndarray] = []
    text_embs: list[np.ndarray] = []
    ids: list[str] = []
    metas: list[dict] = []
    missing = 0

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Construyendo embeddings"):
        img_path = row["image_path"]
        if not os.path.exists(img_path):
            print("⚠️ Imagen no encontrada:", img_path)
            missing += 1
            continue

        # Embedding visual
        img_v = image_to_embedding(clip_model, img_path)
        # Embedding textual (diagnóstico)
        txt_v = text_to_embedding_openai(str(row["diagnostico"]))

        image_embs.append(img_v)
        text_embs.append(txt_v)
        ids.append(os.path.basename(img_path))
        metas.append({k: row.get(k, None) for k in row.index})

    if len(image_embs) == 0:
        raise RuntimeError(
            "No se crearon embeddings. Revisa paths de imágenes en el CSV."
        )

    image_embs_arr = np.vstack(image_embs).astype("float32")
    text_embs_arr = np.vstack(text_embs).astype("float32")

    np.savez_compressed(
        save_path,
        image_embeddings=image_embs_arr,
        text_embeddings=text_embs_arr,
        ids=np.array(ids),
        metadata=json.dumps(metas),
    )

    print(
        f"Embeddings guardados en {save_path} (imágenes faltantes: {missing})"
    )
    return image_embs_arr, text_embs_arr, ids, metas


def load_embeddings(
    path: str = EMBEDDINGS_FILE,
) -> tuple[np.ndarray, np.ndarray, list[str], list[dict]]:
    """Carga embeddings previamente guardados en formato .npz."""
    print("Cargando embeddings existentes:", path)
    data = np.load(path, allow_pickle=True)
    img_embs = data["image_embeddings"]
    text_embs = data["text_embeddings"]
    ids = data["ids"].tolist()
    metas = json.loads(str(data["metadata"]))
    return img_embs, text_embs, ids, metas


def build_faiss_index(
    embeddings: np.ndarray,
    use_ivf: bool = False,
    nlist: int = 100,
) -> faiss.Index:
    """
    Construye y devuelve un índice FAISS para los embeddings proporcionados.
    """
    d = embeddings.shape[1]
    if use_ivf:
        quantizer = faiss.IndexFlatIP(d)
        index = faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_INNER_PRODUCT)
        print("Entrenando índice IVF (puede tardar)...")
        index.train(embeddings)
        index.add(embeddings)
    else:
        index = faiss.IndexFlatIP(d)
        index.add(embeddings)
    return index
