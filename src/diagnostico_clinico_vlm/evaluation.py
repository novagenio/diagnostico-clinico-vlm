"""
Módulo de evaluación: precision@k y clasificador supervisado simple.
"""

import faiss
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


def precision_at_k(
    idx_img: faiss.Index,
    img_embs: np.ndarray,
    ids: list[str],
    metas: list[dict],
    k: int = 5,
) -> float:
    """
    Calcula precision@k verificando si el diagnóstico verdadero está en los
    diagnósticos de los vecinos.
    """
    correct = 0
    total = 0
    for i in range(len(ids)):
        q = img_embs[i].reshape(1, -1)
        _, indices = idx_img.search(q, k + 1)
        neighbors = [ids[j] for j in indices[0] if j != i][:k]
        true_diag = metas[i].get("diagnostico")
        retrieved_diag = [
            metas[ids.index(n)].get("diagnostico") for n in neighbors
        ]
        if true_diag in retrieved_diag:
            correct += 1
        total += 1
    return correct / total if total > 0 else 0.0


def train_simple_classifier(
    img_embs: np.ndarray,
    metas: list[dict],
    label_key: str = "diagnostico",
) -> tuple[LogisticRegression, dict[str, int]]:
    """
    Entrena un LogisticRegression sencillo sobre los embeddings visuales.
    Retorna el clasificador y el mapeo label -> id.
    """
    labels = [m.get(label_key, "__unk__") for m in metas]
    uniq = sorted(set(labels))
    label2id = {label: i for i, label in enumerate(uniq)}
    y = np.array([label2id[label] for label in labels])
    x = img_embs

    if len(uniq) < 2:
        print(
            f"Advertencia: solo se encontró 1 clase ({uniq}). "
            "Se requieren al menos 2 clases para entrenar el clasificador."
        )
        clf = LogisticRegression(max_iter=1000)
        return clf, label2id

    clf = LogisticRegression(max_iter=1000)
    clf.fit(x, y)
    preds = clf.predict(x)
    acc = accuracy_score(y, preds)
    print(f"Clasificador entrenado ({len(uniq)} clases). Accuracy (train): {acc:.4f}")
    return clf, label2id
