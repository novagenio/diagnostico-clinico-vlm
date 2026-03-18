# Diagnóstico Clínico VLM

Pipeline RAG (Retrieval-Augmented Generation) con Vision Language Model para diagnóstico clínico basado en imágenes médicas.

## Descripción

Este proyecto implementa un pipeline que combina:
- **CLIP** (via sentence-transformers) para extraer embeddings visuales de imágenes médicas
- **OpenAI Embeddings** para representaciones textuales de diagnósticos
- **FAISS** para búsqueda eficiente de vecinos cercanos
- **Clasificador supervisado** (LogisticRegression) sobre embeddings visuales

## Estructura del proyecto

```
diagnostico-clinico-vlm/
├── src/
│   └── diagnostico_clinico_vlm/
│       ├── __init__.py          # Paquete principal
│       ├── __main__.py          # Punto de entrada como módulo
│       ├── config.py            # Configuración general
│       ├── utils.py             # Utilidades comunes
│       ├── encoders.py          # Encoders CLIP y OpenAI
│       ├── data_loader.py       # Carga de datos y descarga de samples
│       ├── indexer.py           # Construcción de índice FAISS
│       ├── search.py            # Búsqueda por imagen y texto
│       ├── evaluation.py        # Métricas y clasificador
│       ├── generative_diagnosis.py # Diagnóstico con IA generativa (GPT-4o)
│       └── pipeline.py          # Pipeline principal
├── dataset/                     # CSV con pares imagen-diagnóstico
├── embeddings/                  # Embeddings generados (.npz)
├── images/                      # Imágenes descargadas/procesadas
├── requirements.txt
├── pyproject.toml
└── README.md
```

## Instalación

```bash
# Clonar el repositorio
git clone <repo-url>
cd diagnostico-clinico-vlm

# Crear entorno virtual
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# .venv\Scripts\activate   # Windows

# Instalar dependencias
pip install -r requirements.txt
```

## Configuración

1. Configura tu clave de OpenAI como variable de entorno:
   ```bash
   export OPENAI_API_KEY="tu-clave-aquí"
   ```

2. Prepara tu dataset en `dataset/labels.csv` con columnas:
   - `image_path`: ruta a la imagen
   - `diagnostico`: texto del diagnóstico

## Uso

```bash
# Ejecutar el pipeline completo (con sample de prueba desde Hugging Face)
python -m diagnostico_clinico_vlm

# O importar módulos individuales
python -c "from diagnostico_clinico_vlm.encoders import load_clip_model; model = load_clip_model()"
```

## Funcionalidades

### Retrieval y Embeddings

| Función | Descripción |
|---------|-------------|
| `download_sample_nih()` | Descarga sample NIH desde Hugging Face |
| `image_to_embedding()` | Embedding visual con CLIP |
| `text_to_embedding_openai()` | Embedding textual con OpenAI |
| `build_faiss_index()` | Índice FAISS para búsqueda rápida |
| `search_by_image()` | Búsqueda por imagen (k-NN) |
| `search_by_text()` | Búsqueda por texto de diagnóstico |
| `precision_at_k()` | Evaluación de retrieval |
| `train_simple_classifier()` | Clasificador supervisado simple |

### Diagnóstico con IA Generativa (GPT-4o)

| Función | Descripción |
|---------|-------------|
| `generate_diagnosis_from_image()` | Diagnóstico por análisis visual directo con GPT-4o vision |
| `generate_diagnosis_from_rag()` | Diagnóstico generativo basado en casos similares recuperados (RAG) |
| `generate_combined_diagnosis()` | Diagnóstico combinado (visión + RAG) — **método recomendado** |

#### Modos de Diagnóstico Generativo

1. **Solo visión** (`generate_diagnosis_from_image`): Envía la imagen médica directamente a GPT-4o para obtener un análisis visual con diagnósticos diferenciales.

2. **Solo RAG** (`generate_diagnosis_from_rag`): Usa los casos similares recuperados por FAISS como contexto para que el LLM genere un diagnóstico estructurado.

3. **Combinado** (`generate_combined_diagnosis`): Combina ambos enfoques — el modelo analiza la imagen y los casos similares simultáneamente para producir el diagnóstico más completo. **Este es el método recomendado.**

#### Ejemplo de uso

```python
from diagnostico_clinico_vlm import (
    generate_diagnosis_from_image,
    generate_diagnosis_from_rag,
    generate_combined_diagnosis,
)

# Diagnóstico por visión directa
diagnostico = generate_diagnosis_from_image("ruta/a/imagen_medica.png")

# Diagnóstico basado en RAG (requiere casos similares del sistema de búsqueda)
diagnostico_rag = generate_diagnosis_from_rag(
    similar_cases=resultados_busqueda,
    query_description="Lesión cutánea en brazo derecho",
)

# Diagnóstico combinado (visión + RAG) — RECOMENDADO
diagnostico_completo = generate_combined_diagnosis(
    image_path="ruta/a/imagen_medica.png",
    similar_cases=resultados_busqueda,
    query_description="Lesión cutánea en brazo derecho",
)
```

> **IMPORTANTE**: Los diagnósticos generados son orientativos y NO reemplazan el juicio clínico de un profesional médico. Siempre consulte con un especialista.

## Buenas prácticas

- **Anonimización**: Revisa y anonimiza cualquier PHI antes de usar datos clínicos reales
- **Seguridad**: Usa variables de entorno para claves API, nunca las incluyas en el código
- **Evaluación clínica**: Coordina con especialistas médicos para validar resultados
- **Versionado**: Documenta los modelos utilizados (CLIP, OpenAI) en cada ejecución

## Requisitos

- Python >= 3.10
- OPENAI_API_KEY configurada en variables de entorno
- ~2GB de espacio para modelos CLIP (primera ejecución)
