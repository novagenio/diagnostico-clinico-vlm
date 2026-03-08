"""
Módulo de carga de datos: lectura de CSV y descarga de samples desde Hugging Face.
"""

import csv
import io
import os

import pandas as pd
from PIL import Image

from .config import DATA_CSV, IMAGES_DIR

# Optional: HF datasets
try:
    from datasets import load_dataset

    HF_DATASETS_AVAILABLE = True
except ImportError:
    HF_DATASETS_AVAILABLE = False


def load_pairs_from_csv(csv_path: str = DATA_CSV) -> pd.DataFrame:
    """
    Lee un CSV con los pares imagen <-> diagnóstico.
    Requiere columnas: image_path, diagnostico.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"{csv_path} no existe. Crea un CSV con columnas: image_path, diagnostico, ..."
        )
    df = pd.read_csv(csv_path)
    required = {"image_path", "diagnostico"}
    if not required.issubset(set(df.columns)):
        raise ValueError(f"CSV debe contener columnas: {required}")
    return df


# Mapeo de códigos de diagnóstico a nombres legibles en español
_DX_LABELS: dict[str, str] = {
    "akiec": "Queratosis actínica / Carcinoma intraepitelial",
    "bcc": "Carcinoma basocelular",
    "bkl": "Queratosis benigna",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Nevo melanocítico",
    "vasc": "Lesión vascular",
    "actinic_keratoses": "Queratosis actínica",
}


def download_sample_nih(
    n_samples: int = 200,
    dataset_name: str = "marmal88/skin_cancer",
) -> str | None:
    """
    Descarga un pequeño sample de un dataset médico desde Hugging Face,
    guarda n_samples imágenes en ./images/ y crea dataset/labels.csv
    con columnas image_path,diagnostico para pruebas rápidas.

    Por defecto usa 'marmal88/skin_cancer' (HAM10000 - dermatología).
    Campos esperados: image (PIL), dx (diagnóstico).

    Retorna la ruta al CSV generado o None si falla.
    """
    if not HF_DATASETS_AVAILABLE:
        print(
            "Hugging Face 'datasets' no está instalado. Ejecuta: pip install datasets"
        )
        return None

    os.makedirs(IMAGES_DIR, exist_ok=True)
    os.makedirs("dataset", exist_ok=True)

    print(
        f"Intentando cargar dataset Hugging Face: {dataset_name} (puede tardar)..."
    )
    try:
        ds = load_dataset(dataset_name, split="train")
        # Shuffle para obtener diversidad de diagnósticos en el sample
        ds = ds.shuffle(seed=42)
    except Exception as e:
        print("No se pudo cargar el dataset desde HF:", e)
        print(
            "Prueba manualmente a descargar un dataset público "
            "y crea dataset/labels.csv"
        )
        return None

    rows: list[dict[str, str]] = []
    count = 0
    for item in ds:
        if count >= n_samples:
            break
        try:
            # Extraer imagen (PIL Image)
            pil_img = _extract_pil_image(item)
            if pil_img is None:
                continue

            # Guardar imagen a disco
            out_path = os.path.join(IMAGES_DIR, f"sample_{count:05d}.png")
            pil_img.save(out_path)

            # Extraer diagnóstico
            diag = _extract_diagnosis(item)

            rows.append({"image_path": out_path, "diagnostico": str(diag)})
            count += 1
            if count % 50 == 0:
                print(f"  Procesados {count}/{n_samples} ejemplos...")
        except Exception as e:
            print(f"  Advertencia: error procesando item {count}: {e}")
            continue

    if len(rows) == 0:
        print(
            "No se extrajeron ejemplos del dataset HF. "
            "Revisa el nombre del dataset o descarga manualmente."
        )
        return None

    csv_path = os.path.join("dataset", "labels.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_path", "diagnostico"])
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    print(
        f"Guardado sample con {len(rows)} ejemplos en {csv_path}; "
        f"imágenes en {IMAGES_DIR}"
    )
    return csv_path


# --------------- Helpers internos ---------------


def _extract_pil_image(item: dict) -> Image.Image | None:
    """Extrae una imagen PIL desde un item del dataset HF."""
    for key in ("image", "img", "photo"):
        if key in item and item[key] is not None:
            val = item[key]
            if isinstance(val, Image.Image):
                return val
            # Si es dict con 'bytes', reconstruir
            if isinstance(val, dict) and "bytes" in val:
                return Image.open(io.BytesIO(val["bytes"]))
    return None


def _extract_diagnosis(item: dict) -> str:
    """Extrae el texto de diagnóstico del item, con mapeo a nombres legibles."""
    for key in ("dx", "diagnosis", "finding", "conclusion", "label", "labels", "report"):
        if key in item and item[key] is not None:
            raw = item[key]
            if isinstance(raw, list):
                raw = ", ".join(map(str, raw))
            else:
                raw = str(raw)
            # Intentar mapear a nombre legible
            return _DX_LABELS.get(raw, raw)
    return "no_label"
