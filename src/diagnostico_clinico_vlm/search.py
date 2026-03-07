"""
Módulo de búsqueda: image -> vecinos, text -> vecinos.
"""

import faiss
import numpy as np

from .encoders import text_to_embedding_openai


def search_by_image(
    idx_img: faiss.Index,
    query_emb: np.ndarray,
    ids: list[str],
    metas: list[dict],
    k: int = 5,
) -> list[dict]:
    """
    Busca k vecinos más cercanos en el índice FAISS dado un embedding de imagen.
    """
    q = query_emb.reshape(1, -1).astype("float32")
    distances, indices = idx_img.search(q, k)
    results = []
    for dist, idx in zip(distances[0], indices[0]):
        results.append(
            {"id": ids[idx], "score": float(dist), "metadata": metas[idx]}
        )
    return results


def search_by_text(
    query_text: str,
    text_embs: np.ndarray,
    ids: list[str],
    metas: list[dict],
    k: int = 5,
) -> list[dict]:
    """
    Hace búsqueda por texto: embedding con OpenAI y scan lineal contra text_embs.
    """
    q = text_to_embedding_openai(query_text)
    sims = (text_embs @ q).astype("float32")
    top_idx = np.argsort(-sims)[:k]
    return [
        {"id": ids[i], "score": float(sims[i]), "metadata": metas[i]}
        for i in top_idx
    ]
