"""
Pipeline principal: orquesta todo el flujo de Diagnóstico Clínico VLM.

Incluye diagnóstico con IA generativa (GPT-4o vision + RAG).

Uso:
    python -m diagnostico_clinico_vlm.pipeline
"""

import os

from .config import EMBEDDINGS_FILE
from .data_loader import download_sample_nih, load_pairs_from_csv
from .encoders import image_to_embedding, load_clip_model
from .evaluation import precision_at_k, train_simple_classifier
from .generative_diagnosis import (
    generate_combined_diagnosis,
    generate_diagnosis_from_image,
    generate_diagnosis_from_rag,
)
from .indexer import build_and_save_embeddings, build_faiss_index, load_embeddings
from .search import search_by_image, search_by_text
from .utils import ensure_env_key


def main(use_sample: bool = True) -> None:
    """
    Orquesta todo el pipeline y, si use_sample=True, intenta descargar
    un sample desde HF. Incluye diagnóstico generativo con GPT-4o.
    """
    # 1) Configuración clave OpenAI
    key = ensure_env_key()

    # 2) Cargar encoder visual CLIP
    clip_model = load_clip_model()

    # 3) Obtener CSV de datos
    if use_sample:
        print(
            "use_sample=True -> intentando bajar sample desde Hugging Face "
            "(requiere 'datasets' y 'requests')."
        )
        csv_path = download_sample_nih(n_samples=200)
        if csv_path is None:
            print("Fallo al descargar sample; saliendo.")
            return
    else:
        from .config import DATA_CSV

        csv_path = DATA_CSV

    # 4) Cargar dataset
    try:
        df = load_pairs_from_csv(csv_path)
    except Exception as e:
        print("Error cargando CSV:", e)
        return

    # 5) Build embeddings (si ya existen, las cargamos)
    if os.path.exists(EMBEDDINGS_FILE):
        img_embs, text_embs, ids, metas = load_embeddings()
    else:
        print("Creando embeddings (esto llamará a OpenAI y puede descargar modelos)...")
        img_embs, text_embs, ids, metas = build_and_save_embeddings(df, clip_model)

    # 6) Construir índice FAISS (image embeddings)
    idx_img = build_faiss_index(img_embs, use_ivf=False)
    print("FAISS index creado con", idx_img.ntotal, "vectores.")

    # 7) Evaluación rápida
    for k in (1, 3, 5):
        p = precision_at_k(idx_img, img_embs, ids, metas, k=k)
        print(f"Precision@{k}: {p:.4f}")

    # 8) Entrenar clasificador simple
    clf, label2id = train_simple_classifier(img_embs, metas)

    # 9) Ejemplo de búsqueda por imagen (primera muestra)
    sample_image = df.iloc[0]["image_path"]
    print("\nEjemplo: búsqueda por imagen (query):", sample_image)
    q_emb = image_to_embedding(clip_model, sample_image)
    res = search_by_image(idx_img, q_emb, ids, metas, k=5)
    for r in res:
        print(
            f"- {r['id']} (score={r['score']:.4f}) "
            f"-> {r['metadata'].get('diagnostico')}"
        )

    # 10) Ejemplo de búsqueda por texto
    if key:
        print("\nEjemplo: búsqueda por texto: 'Neumonía lobar derecha'")
        tres = search_by_text("Neumonía lobar derecha", text_embs, ids, metas, k=5)
        for r in tres:
            print(
                f"- {r['id']} (score={r['score']:.4f}) "
                f"-> {r['metadata'].get('diagnostico')}"
            )

    # ── Diagnóstico con IA Generativa ──────────────────────────────────

    if not key:
        print(
            "\nSe omite el diagnóstico generativo porque OPENAI_API_KEY "
            "no está configurada."
        )
    else:
        print("\n" + "=" * 70)
        print("  DIAGNÓSTICO CON IA GENERATIVA (GPT-4o)")
        print("=" * 70)

        # 11) Diagnóstico generativo solo por imagen (GPT-4o vision)
        if os.path.exists(sample_image):
            print("\n[11] Diagnóstico generativo por análisis visual directo:")
            print(f"     Imagen: {sample_image}")
            try:
                diag_vision = generate_diagnosis_from_image(sample_image)
                print(diag_vision)
            except Exception as e:
                print(f"     Error en diagnóstico por visión: {e}")

        # 12) Diagnóstico generativo basado en RAG (casos similares)
        print("\n[12] Diagnóstico generativo basado en casos similares (RAG):")
        try:
            diag_rag = generate_diagnosis_from_rag(
                similar_cases=res,
                query_description="Imagen dermatológica de la muestra de prueba",
            )
            print(diag_rag)
        except Exception as e:
            print(f"     Error en diagnóstico RAG generativo: {e}")

        # 13) Diagnóstico combinado (visión + RAG) — método recomendado
        if os.path.exists(sample_image):
            print("\n[13] Diagnóstico combinado (visión + RAG) — RECOMENDADO:")
            try:
                diag_combined = generate_combined_diagnosis(
                    image_path=sample_image,
                    similar_cases=res,
                    query_description="Imagen dermatológica de la muestra de prueba",
                )
                print(diag_combined)
            except Exception as e:
                print(f"     Error en diagnóstico combinado: {e}")

    # 14) Checklist final
    print("\n" + "=" * 70)
    print("Checklist de buenas prácticas (verifica cada punto manualmente):")
    print("- Anonimización de PHI: revisa tu CSV y metadatos. (NO automatizado aquí)")
    print("- Normalización de embeddings: (textos e imágenes L2-normalizados)")
    print("- Registro de metadatos y trazabilidad: (metadata guardada junto a embeddings)")
    print("- Versionado de modelos: recuerda anotar MODEL_CLIP y OPENAI_MODEL usados.")
    print("- Modelo generativo: GPT-4o para diagnóstico con IA generativa.")
    print("- Seguridad de claves: usa variables de entorno o secret manager en producción.")
    print("- Evaluación clínica: coordinar con especialistas para validar resultados.")
    print("- IMPORTANTE: Los diagnósticos generados son orientativos y NO reemplazan")
    print("  el juicio clínico de un profesional médico.")


if __name__ == "__main__":
    main()
