"""
Módulo de diagnóstico generativo: usa GPT-4o (vision + texto) para generar
diagnósticos clínicos a partir de imágenes médicas y casos similares recuperados.
"""

import base64
import os

import openai

from .config import (
    GENERATIVE_MAX_TOKENS,
    GENERATIVE_MODEL,
    GENERATIVE_TEMPERATURE,
    SYSTEM_PROMPT_DIAGNOSIS,
)


def _encode_image_to_base64(image_path: str) -> str:
    """Lee una imagen desde disco y la codifica en base64 para la API de OpenAI."""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _get_image_media_type(image_path: str) -> str:
    """Determina el media type de la imagen según su extensión."""
    ext = os.path.splitext(image_path)[1].lower()
    media_types = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".gif": "image/gif",
        ".webp": "image/webp",
    }
    return media_types.get(ext, "image/png")


def generate_diagnosis_from_image(
    image_path: str,
    model: str = GENERATIVE_MODEL,
    temperature: float = GENERATIVE_TEMPERATURE,
    max_tokens: int = GENERATIVE_MAX_TOKENS,
) -> str:
    """
    Genera un diagnóstico clínico preliminar analizando directamente una imagen
    médica con GPT-4o (capacidad de visión).

    Args:
        image_path: Ruta a la imagen médica.
        model: Modelo generativo a usar.
        temperature: Temperatura de generación (menor = más determinista).
        max_tokens: Número máximo de tokens en la respuesta.

    Returns:
        Texto con el diagnóstico generado por el modelo.
    """
    b64_image = _encode_image_to_base64(image_path)
    media_type = _get_image_media_type(image_path)

    user_prompt = (
        "Analiza la siguiente imagen médica y proporciona:\n"
        "1. **Descripción visual**: Qué observas en la imagen.\n"
        "2. **Hallazgos relevantes**: Características clínicas destacables.\n"
        "3. **Posibles diagnósticos**: Lista de diagnósticos diferenciales ordenados "
        "por probabilidad.\n"
        "4. **Recomendaciones**: Estudios adicionales o acciones sugeridas.\n\n"
        "Recuerda que este análisis es orientativo y debe ser validado por un especialista."
    )

    try:
        response = openai.chat.completions.create(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT_DIAGNOSIS},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{media_type};base64,{b64_image}",
                                "detail": "high",
                            },
                        },
                    ],
                },
            ],
        )
        return response.choices[0].message.content or ""
    except Exception as e:
        print(f"Error en generate_diagnosis_from_image: {e}")
        raise


def generate_diagnosis_from_rag(
    similar_cases: list[dict],
    query_description: str = "",
    model: str = GENERATIVE_MODEL,
    temperature: float = GENERATIVE_TEMPERATURE,
    max_tokens: int = GENERATIVE_MAX_TOKENS,
) -> str:
    """
    Genera un diagnóstico clínico usando casos similares recuperados por RAG
    como contexto para el modelo generativo.

    Args:
        similar_cases: Lista de diccionarios con casos similares (del módulo search).
            Cada caso tiene: id, score, metadata (con 'diagnostico').
        query_description: Descripción opcional del caso a diagnosticar.
        model: Modelo generativo a usar.
        temperature: Temperatura de generación.
        max_tokens: Número máximo de tokens en la respuesta.

    Returns:
        Texto con el diagnóstico generado basado en los casos similares.
    """
    cases_text = _format_similar_cases(similar_cases)

    user_prompt = (
        "Basándote en los siguientes casos clínicos similares recuperados de nuestra "
        "base de datos, genera un diagnóstico clínico estructurado.\n\n"
        f"**Casos similares encontrados:**\n{cases_text}\n\n"
    )

    if query_description:
        user_prompt += f"**Descripción del caso actual:** {query_description}\n\n"

    user_prompt += (
        "Proporciona:\n"
        "1. **Diagnóstico más probable**: Basado en la frecuencia y similitud de los casos.\n"
        "2. **Diagnósticos diferenciales**: Otros diagnósticos posibles según los casos.\n"
        "3. **Nivel de confianza**: Alto/Medio/Bajo, basado en la concordancia entre casos.\n"
        "4. **Justificación**: Razonamiento clínico basado en los casos recuperados.\n"
        "5. **Recomendaciones**: Estudios o acciones sugeridas para confirmar.\n\n"
        "Recuerda que este análisis es orientativo y debe ser validado por un especialista."
    )

    try:
        response = openai.chat.completions.create(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT_DIAGNOSIS},
                {"role": "user", "content": user_prompt},
            ],
        )
        return response.choices[0].message.content or ""
    except Exception as e:
        print(f"Error en generate_diagnosis_from_rag: {e}")
        raise


def generate_combined_diagnosis(
    image_path: str,
    similar_cases: list[dict],
    query_description: str = "",
    model: str = GENERATIVE_MODEL,
    temperature: float = GENERATIVE_TEMPERATURE,
    max_tokens: int = GENERATIVE_MAX_TOKENS,
) -> str:
    """
    Genera un diagnóstico clínico completo combinando:
    - Análisis visual directo de la imagen médica (GPT-4o vision).
    - Contexto de casos similares recuperados por RAG.

    Este es el método recomendado para obtener el diagnóstico más completo.

    Args:
        image_path: Ruta a la imagen médica a analizar.
        similar_cases: Casos similares del sistema de retrieval (RAG).
        query_description: Descripción opcional del caso.
        model: Modelo generativo a usar.
        temperature: Temperatura de generación.
        max_tokens: Número máximo de tokens en la respuesta.

    Returns:
        Texto con el diagnóstico combinado (visión + RAG).
    """
    b64_image = _encode_image_to_base64(image_path)
    media_type = _get_image_media_type(image_path)
    cases_text = _format_similar_cases(similar_cases)

    user_prompt = (
        "Realiza un diagnóstico clínico completo combinando el análisis visual de la "
        "imagen médica adjunta con los casos similares recuperados de nuestra base de datos.\n\n"
        f"**Casos similares encontrados (RAG):**\n{cases_text}\n\n"
    )

    if query_description:
        user_prompt += f"**Descripción del caso actual:** {query_description}\n\n"

    user_prompt += (
        "Proporciona un informe estructurado con:\n"
        "1. **Análisis visual**: Descripción de lo observado en la imagen.\n"
        "2. **Correlación con casos similares**: Concordancia con los casos recuperados.\n"
        "3. **Diagnóstico principal**: El diagnóstico más probable con justificación.\n"
        "4. **Diagnósticos diferenciales**: Alternativas ordenadas por probabilidad.\n"
        "5. **Nivel de confianza**: Alto/Medio/Bajo con explicación.\n"
        "6. **Recomendaciones clínicas**: Estudios adicionales o acciones sugeridas.\n\n"
        "IMPORTANTE: Este análisis es orientativo y debe ser validado por un especialista médico."
    )

    try:
        response = openai.chat.completions.create(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT_DIAGNOSIS},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{media_type};base64,{b64_image}",
                                "detail": "high",
                            },
                        },
                    ],
                },
            ],
        )
        return response.choices[0].message.content or ""
    except Exception as e:
        print(f"Error en generate_combined_diagnosis: {e}")
        raise


def _format_similar_cases(similar_cases: list[dict]) -> str:
    """Formatea los casos similares como texto legible para incluir en el prompt."""
    if not similar_cases:
        return "(No se encontraron casos similares)"

    lines: list[str] = []
    for i, case in enumerate(similar_cases, 1):
        case_id = case.get("id", "N/A")
        score = case.get("score", 0.0)
        metadata = case.get("metadata", {})
        diagnostico = metadata.get("diagnostico", "Sin diagnóstico")
        lines.append(
            f"  {i}. Caso {case_id} (similitud: {score:.4f}) - "
            f"Diagnóstico: {diagnostico}"
        )
    return "\n".join(lines)
