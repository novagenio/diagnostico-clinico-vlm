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

## Buenas prácticas

- **Anonimización**: Revisa y anonimiza cualquier PHI antes de usar datos clínicos reales
- **Seguridad**: Usa variables de entorno para claves API, nunca las incluyas en el código
- **Evaluación clínica**: Coordina con especialistas médicos para validar resultados
- **Versionado**: Documenta los modelos utilizados (CLIP, OpenAI) en cada ejecución

## Requisitos

- Python >= 3.10
- OPENAI_API_KEY configurada en variables de entorno
- ~2GB de espacio para modelos CLIP (primera ejecución)
