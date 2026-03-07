"""
Módulo de carga de datos: lectura de CSV y descarga de samples desde Hugging Face.
"""

import csv
import os
from shutil import copyfile

import pandas as pd

from .config import DATA_CSV, IMAGES_DIR

# Optional: HF datasets
try:
    from datasets import load_dataset

    HF_DATASETS_AVAILABLE = True
except ImportError:
    HF_DATASETS_AVAILABLE = False

# Optional: requests para descargar imágenes remotas
try:
    import requests

    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False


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


def download_sample_nih(
    n_samples: int = 200,
    dataset_name: str = "ud-medical/nih-chest-x-ray-dataset",
) -> str | None:
    """
    Descarga un pequeño sample del NIH-like chest x-ray dataset usando
    Hugging Face datasets, guarda n_samples imágenes en ./images/ y crea
    dataset/labels.csv con columnas image_path,diagnostico para pruebas rápidas.

    Retorna la ruta al CSV generado o None si falla.
    """
    if not HF_DATASETS_AVAILABLE:
        print(
            "Hugging Face 'datasets' no está instalado. Ejecuta: pip install datasets"
        )
        return None
    if not REQUESTS_AVAILABLE:
        print("La librería 'requests' no está instalada. Ejecuta: pip install requests")
        return None

    os.makedirs(IMAGES_DIR, exist_ok=True)
    os.makedirs("dataset", exist_ok=True)

    print(
        f"Intentando cargar dataset Hugging Face: {dataset_name} (puede tardar)..."
    )
    try:
        ds = load_dataset(dataset_name, split="train")
    except Exception as e:
        print("No se pudo cargar el dataset desde HF:", e)
        print(
            "Prueba manualmente a descargar un dataset público "
            "(e.g., NIH via Kaggle) y crea dataset/labels.csv"
        )
        return None

    rows: list[dict[str, str]] = []
    count = 0
    for item in ds:
        if count >= n_samples:
            break
        try:
            img_field = _extract_image_field(item)
            img_path_val = _resolve_image_path(img_field, count)
            if img_path_val is None:
                continue

            diag = _extract_diagnosis(item)

            # Si path es remoto (http/https), descargar
            if isinstance(img_path_val, str) and img_path_val.startswith("http"):
                img_path_val = _download_remote_image(img_path_val, count)
                if img_path_val is None:
                    continue
            elif isinstance(img_path_val, str) and os.path.exists(img_path_val):
                out_path = os.path.join(IMAGES_DIR, f"nih_sample_{count:05d}.png")
                try:
                    copyfile(img_path_val, out_path)
                    img_path_val = out_path
                except Exception:
                    continue
            else:
                continue

            rows.append({"image_path": img_path_val, "diagnostico": str(diag)})
            count += 1
        except Exception:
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


def _extract_image_field(item: dict) -> object:
    """Heurística para localizar la imagen en un item del dataset."""
    for key in ("image", "img", "image_path"):
        if key in item:
            return item[key]
    return None


def _resolve_image_path(img_field: object, index: int) -> str | None:
    """Resuelve el campo de imagen a un path utilizable."""
    if img_field is None:
        return None
    if isinstance(img_field, dict) and "path" in img_field:
        return img_field["path"]
    if isinstance(img_field, str):
        return img_field
    # Intentar guardar como PIL Image
    try:
        out_path = os.path.join(IMAGES_DIR, f"nih_sample_{index:05d}.png")
        img_field.save(out_path)  # type: ignore[union-attr]
        return out_path
    except Exception:
        return None


def _extract_diagnosis(item: dict) -> str:
    """Extrae el texto de diagnóstico/finding del item."""
    for key in ("finding", "conclusion", "label", "labels", "diagnosis", "report"):
        if key in item and item[key]:
            diag = item[key]
            if isinstance(diag, list):
                return ", ".join(map(str, diag))
            return str(diag)
    return "no_label"


def _download_remote_image(url: str, index: int) -> str | None:
    """Descarga una imagen remota y la guarda localmente."""
    try:
        resp = requests.get(url, timeout=30)  # type: ignore[union-attr]
        if resp.status_code == 200:
            out_path = os.path.join(IMAGES_DIR, f"nih_sample_{index:05d}.png")
            with open(out_path, "wb") as f:
                f.write(resp.content)
            return out_path
    except Exception:
        pass
    return None
