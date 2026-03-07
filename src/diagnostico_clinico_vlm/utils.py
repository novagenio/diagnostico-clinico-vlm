"""
Funciones auxiliares y utilidades comunes.
"""

import os

import numpy as np
import openai


def l2_normalize(v: np.ndarray) -> np.ndarray:
    """Normaliza un vector por su norma L2."""
    v = np.array(v, dtype="float32")
    n = np.linalg.norm(v)
    if n == 0:
        return v
    return v / n


def ensure_env_key() -> str | None:
    """
    Lee OPENAI_API_KEY desde las variables de entorno y la configura en openai.api_key.
    Retorna la clave o None si no está definida.
    """
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        print("⚠️  OPENAI_API_KEY no encontrada. Define OPENAI_API_KEY en tu entorno.")
    else:
        openai.api_key = key
    return key
