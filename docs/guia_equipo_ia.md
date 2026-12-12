# Guía de desarrollo con agentes de IA — Caso Netflix (Minería de Datos I)

Esta guía coordina el trabajo paralelo de los **3 integrantes** del equipo usando agentes de inteligencia artificial (Copilot, Cursor, Claude Code, Gemini, entre otros) sobre el repositorio `netflix-recommender`. Coloca este archivo en la raíz del proyecto (`GUIA_EQUIPO_IA.md`) y pídele a tu agente que lo lea completo **antes de escribir o modificar código**.

> Si tu agente lee instrucciones automáticas por nombre estándar, puedes duplicar o enlazar las secciones de reglas globales y contratos dentro de `AGENTS.md`.

## 1. Reglas globales obligatorias para cualquier agente

1. **Entorno de ejecución:** el proyecto se edita localmente en **VS Code** con la extensión de **Jupyter**, pero se ejecuta principalmente en un **kernel remoto de Google Colab**. **No instalar ni agregar `jupyterlab`** a `pyproject.toml`. El entorno gestionado con `uv` conserva `ipykernel` únicamente como respaldo local y registro reproducible de dependencias.
2. **Datos en Hugging Face:** las URLs de **MovieLens 32M (`ml-32m`)** (copia en repositorio público propio del original de GroupLens) viven en `data/cruda/ml-32m/hf-data-url.json`. En Colab los archivos deben descargarse **directamente desde Hugging Face** al almacenamiento temporal del runtime. Nunca subas archivos `.csv` o `.parquet` pesados a Git.
3. **Inspeccionar antes de asumir:** antes de escribir código de lectura, el agente debe abrir `data/cruda/ml-32m/hf-data-url.json` para usar sus claves exactas. Prohibido inventar URLs, nombres de columnas, tamaños del dataset o resultados numéricos.
4. **Cuidar la RAM con `ml-32m`:** prohibido construir matrices densas usuario–película (`pivot_table`, `.toarray()` completo) o evaluar todos los pares usuario × película en memoria. Usar siempre matrices dispersas (`scipy.sparse.csr_matrix` / `csc_matrix`), tipos compactos (`int32`, `float32`, `int8`) y el filtrado o muestreo reproducible definido en `src/data.py`.
5. **Cero fuga de datos (*data leakage*):**
   - Prohibido usar partición aleatoria (`train_test_split`) para la evaluación principal; la división debe ser estrictamente **temporal**.
   - Popularidad, normalizadores (`min-max` / `z-score`), matrices de similitud, factores latentes y afinidades de género por franja horaria deben ajustarse **solo con `train`** (o `train_sub` al ajustar hiperparámetros contra `val`).
6. **Constantes compartidas (no modificar sin acuerdo del equipo):**
   - `RANDOM_SEED = 42`
   - `POSITIVE_THRESHOLD = 4.0` (`rating >= 4.0` como señal implícita positiva)
   - `TOP_K = 10`
   - `TRAIN_QUANTILE = 0.80` (80 % más antiguo para `train`, 20 % más reciente para `test`)
   - `VAL_QUANTILE = 0.80` (aplicado dentro de `train` para obtener `train_sub` y `val`)
7. **No copiar `Hybrid.zip`:** si el agente detecta la carpeta `Hybrid` de referencia de clase, debe ignorarla para implementación (usa TensorFlow 1.x obsoleto, división aleatoria y métricas HR/ARHR distintas a la rúbrica).
8. **Propiedad de archivos:** cada agente solo edita los archivos asignados a su integrante. Si detecta que necesita un cambio en el módulo de un compañero, debe documentarlo como solicitud breve y **no editar el archivo ajeno**. `pyproject.toml`, `uv.lock`, `.gitignore` y `README.md` solo se modifican previo acuerdo grupal.
9. **Idioma y exportación de salidas:** código con nombres claros en `snake_case`, comentarios y docstrings en español, gráficos con títulos/ejes en español guardados en `outputs/figures/` a `300 dpi` (`.png`) y tablas guardadas en `outputs/tables/` (`.csv`).
10. **Control de `.gitignore`:** mantener ignorado el contenido pesado de `data/` sin ocultar `hf-data-url.json`:

```gitignore
data/*
!data/cruda/
data/cruda/*
!data/cruda/ml-32m/
data/cruda/ml-32m/*
!data/cruda/ml-32m/hf-data-url.json
.env
.venv/
__pycache__/
.ipynb_checkpoints/
```

## 2. Propiedad de archivos por integrante

| Integrante | ID | Rama Git | Archivos editables | Archivos de solo lectura |
| :--- | :--- | :--- | :--- | :--- |
| Vásquez Rojas Davy Fabricio | **I3** | `feat/eda` | `src/data.py`, `notebooks/01_eda.ipynb`, `outputs/figures/fig01–fig04*`, `outputs/tables/tab01*` | `data/cruda/ml-32m/hf-data-url.json`, `README.md`, `GUIA_EQUIPO_IA.md` |
| Cruz Zuta Enoc Nehemías | **I1** | `feat/modelos` | `src/models.py`, `notebooks/02_experimentos.ipynb`, `outputs/figures/fig05*`, `outputs/tables/tab02*`, `outputs/tables/best_params.json` | `src/data.py`, `src/metrics.py`, `data/procesado/*`, `GUIA_EQUIPO_IA.md` |
| López Llaja Abel Ricardo | **I2** | `feat/evaluacion` | `src/metrics.py`, `src/homepage.py`, `notebooks/03_caso_netflix.ipynb`, `outputs/figures/fig06*`, `outputs/tables/tab03–tab04*` | `src/data.py`, `src/models.py`, `data/procesado/*`, `outputs/tables/best_params.json`, `GUIA_EQUIPO_IA.md` |

## 3. Celda inicial estándar (VS Code + kernel de Google Colab o local)

Como el kernel de Google Colab corre en una máquina virtual remota, **no ve automáticamente** tu carpeta local `src/` ni `data/cruda/ml-32m/hf-data-url.json`. Los tres notebooks deben empezar con esta celda (reemplazando los valores entre corchetes antes de correr en Colab):

```python
import os
import subprocess
import sys
from pathlib import Path

RANDOM_SEED = 42
REPO_URL = "[URL_DEL_REPOSITORIO_GITHUB]"
BRANCH = "[RAMA_DE_TRABAJO]"  # p. ej. feat/eda, feat/modelos, feat/evaluacion o main

def setup_environment() -> Path:
    cwd = Path.cwd().resolve()
    # Ejecución local (desde la raíz o desde notebooks/)
    for candidate in (cwd, cwd.parent):
        if (candidate / "src").is_dir() and (candidate / "data" / "cruda" / "ml-32m" / "hf-data-url.json").is_file():
            os.chdir(candidate)
            if str(candidate) not in sys.path:
                sys.path.insert(0, str(candidate))
            print(f"Entorno local detectado: {candidate}")
            return candidate

    # Ejecución remota (kernel de Google Colab conectado desde VS Code)
    repo_dir = Path("/content/netflix-recommender")
    if not repo_dir.exists():
        subprocess.run(["git", "clone", "-b", BRANCH, REPO_URL, str(repo_dir)], check=True)
    else:
        subprocess.run(["git", "-C", str(repo_dir), "fetch", "origin"], check=True)
        subprocess.run(["git", "-C", str(repo_dir), "checkout", BRANCH], check=True)
        subprocess.run(["git", "-C", str(repo_dir), "pull", "origin", BRANCH], check=True)

    os.chdir(repo_dir)
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
    print(f"Entorno remoto (Colab) listo en: {repo_dir} (rama: {BRANCH})")
    return repo_dir

ROOT_DIR = setup_environment()
# Si en Colab falta alguna librería puntual (p. ej. implicit o pyarrow), instalarla aquí con %pip install -q <paquete>
```

> **Advertencia sobre disco efímero:** si generas archivos en `outputs/figures/` o `outputs/tables/` desde Colab, descárgalos a tu copia local (o respalda en Drive) antes de cerrar la sesión para poder subirlos a tu rama en Git.

## 4. Contratos compartidos de datos e interfaces (`src/`)

Respetar exactamente estos nombres de archivos, columnas y firmas garantiza que `03_caso_netflix.ipynb` integre todo sin reescribir código.

### 4.1 Esquema de archivos en `data/procesado/`

| Archivo | Columnas y tipos exactos | Descripción |
| :--- | :--- | :--- |
| `train.parquet` | `userId` (`int32`), `movieId` (`int32`), `rating` (`float32`), `timestamp` (`int64`), `fecha` (`datetime64[ns]`), `hora` (`int8`), `dia_semana` (`int8`), `franja_horaria` (`str`) | 80 % más antiguo para entrenamiento final. |
| `train_sub.parquet` | Igual que `train.parquet` | 80 % más antiguo dentro de `train` para entrenar durante tuning. |
| `val.parquet` | Igual que `train.parquet` | 20 % más reciente dentro de `train` para elegir `k`, factores y pesos. |
| `test.parquet` | Igual que `train.parquet` | 20 % más reciente global, reservado exclusivamente para evaluación final. |
| `movies_clean.parquet` | `movieId` (`int32`), `title` (`str`), `genres` (`str`), `anio` (`Int16`) | Catálogo limpio; `anio` se extrae del paréntesis del título (permite nulos). |
| `metadata_split.json` | Claves JSON serializables | Fechas de corte (`corte_test`, `corte_val`), filtros/muestreo aplicados, `seed` y conteos de *cold start* (usuarios y películas presentes en `test` que no aparecen en `train`). |

Convención fija para `franja_horaria` (a partir de `hora` en formato 0–23; `dia_semana` con `0 = lunes` ... `6 = domingo`):

- `madrugada`: `0` a `5`
- `manana`: `6` a `11`
- `tarde`: `12` a `17`
- `noche`: `18` a `23`

Si el volumen completo de `ml-32m` supera la memoria o el tiempo razonable de Colab, I3 puede generar además una muestra reproducible con el mismo esquema bajo `data/procesado/dev_sample/` para pruebas rápidas de desarrollo, y documentar claramente si la corrida final usa todo `ml-32m` filtrado o un subconjunto muestreado.

### 4.2 Firmas mínimas en `src/data.py` (dueño: I3)

```python
from pathlib import Path
from typing import Any
import pandas as pd
from scipy.sparse import csr_matrix

def load_hf_urls(json_path: Path = Path("data/cruda/ml-32m/hf-data-url.json")) -> dict[str, Any]: ...
def download_movielens(urls: dict[str, Any], dest_dir: Path, force: bool = False) -> dict[str, Path]: ...
def prepare_movies(movies_path: Path) -> pd.DataFrame: ...
def prepare_ratings(
    ratings_path: Path,
    min_user_ratings: int = 20,
    min_item_ratings: int = 20,
    sample_users: int | None = None,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]: ...
def temporal_split(
    ratings: pd.DataFrame,
    train_quantile: float = 0.80,
    val_quantile: float = 0.80,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]: ...
def build_interaction_matrix(
    df: pd.DataFrame,
    user_to_idx: dict[int, int] | None = None,
    item_to_idx: dict[int, int] | None = None,
) -> tuple[csr_matrix, dict[int, int], dict[int, int]]: ...
def save_processed(splits: dict[str, pd.DataFrame], movies: pd.DataFrame, metadata: dict[str, Any], out_dir: Path) -> None: ...
def load_processed(processed_dir: Path = Path("data/procesado")) -> dict[str, Any]: ...
```

### 4.3 Firmas mínimas en `src/models.py` (dueño: I1)

Todos los recomendadores deben heredar de `BaseRecommender` y devolver el mismo formato:

```python
from abc import ABC, abstractmethod
from collections.abc import Sequence
import numpy as np
import pandas as pd

class BaseRecommender(ABC):
    name: str
    supports_rating_prediction: bool = False

    @abstractmethod
    def fit(self, train_df: pd.DataFrame, movies_df: pd.DataFrame | None = None) -> "BaseRecommender": ...

    def predict_ratings(self, pairs_df: pd.DataFrame) -> np.ndarray:
        """Recibe DataFrame con ['userId', 'movieId'] y retorna array float32 en [0.5, 5.0]."""
        raise NotImplementedError(f"{self.name} no predice calificaciones explícitas.")

    @abstractmethod
    def recommend(
        self,
        user_ids: Sequence[int],
        k: int = 10,
        exclude_seen: bool = True,
        context: dict[int, str] | None = None,
    ) -> pd.DataFrame:
        """Retorna columnas exactas: ['userId', 'movieId', 'score', 'rank'] (rank de 1 a k)."""
```

Clases requeridas:

1. `PopularityRecommender` (`supports_rating_prediction = False`): ranking global por número de calificaciones o promedio ponderado con mínimo de votos.
2. `ItemKNNRecommender` (`supports_rating_prediction = True`): filtrado colaborativo basado en ítems con similitud coseno dispersa (guardando solo los `top-k` vecinos por ítem para no agotar RAM).
3. `MatrixFactorizationRecommender` (`supports_rating_prediction = True`): `TruncatedSVD` centrado por usuario/ítem, ALS u otro factorizador reproducible con `seed = 42`.
4. `HybridRecommender` (`supports_rating_prediction = False`): normaliza por usuario (`min-max` protegido contra división por cero o `z-score`) los puntajes candidatos de Item-KNN y Factorización de matrices y calcula su promedio ponderado (`w_knn + w_mf = 1.0`, o incluyendo `w_pop` si se documenta).
5. `ContextualReranker` (`supports_rating_prediction = False`): toma un pool de `candidate_pool` recomendaciones del modelo híbrido (p. ej. `100` o `200` por usuario) y reordena con `score = alpha * model_norm + beta * pop_norm + gamma * context_norm` (`alpha + beta + gamma = 1.0`), donde `context_norm` mide la afinidad de género del usuario (o global como *fallback*) según su `franja_horaria` aprendida en `train`.

### 4.4 Firmas mínimas en `src/metrics.py` (dueño: I2)

```python
from collections.abc import Sequence
import numpy as np
import pandas as pd

def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float: ...
def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float: ...
def evaluate_ranking(
    recs_df: pd.DataFrame,
    test_df: pd.DataFrame,
    k: int = 10,
    positive_threshold: float = 4.0,
    catalog_size: int | None = None,
) -> dict[str, float]: ...
def evaluate_models(
    models: Sequence[Any],
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    k: int = 10,
    positive_threshold: float = 4.0,
    context: dict[int, str] | None = None,
    eval_users: Sequence[int] | None = None,
) -> pd.DataFrame: ...
```

Regla fija para ranking: evaluar únicamente sobre usuarios **presentes en `train`** que tengan **al menos una interacción con `rating >= 4.0` en `test`** (si la cantidad de usuarios evaluables en `ml-32m` hace lenta la corrida, usar una muestra fija con `seed = 42` y documentar el tamaño `n_eval_users` en la tabla y el informe). Reportar `RMSE` y `MAE` como `NaN` (o `—` en tabla del informe) en los modelos donde `supports_rating_prediction = False`.

### 4.5 Firmas mínimas en `src/homepage.py` (dueño: I2)

```python
import pandas as pd

def select_sample_users(train_df: pd.DataFrame, seed: int = 42) -> dict[str, int]:
    """Devuelve {'alto': uid1, 'moderado': uid2, 'bajo': uid3} según actividad en train."""

def build_user_homepage(
    user_id: int,
    train_df: pd.DataFrame,
    movies_df: pd.DataFrame,
    recommender: object,
    pop_scores: pd.Series,
    franja_horaria: str,
    n_per_row: int = 10,
    row_order: list[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """Genera 3 o 4 filas de 10 películas sin repetir movieId ni incluir ítems ya vistos."""

def validate_no_duplicates(homepage: dict[str, pd.DataFrame]) -> bool: ...
```

## 5. Guías individuales y prompts para agentes de IA

### 5.1 Integrante I3 — Vásquez Rojas Davy Fabricio (Datos, EDA y Preparación)

**Rama:** `feat/eda` · **Exposición:** 3 min

**Checklist técnico (Parte B — 3 pts):**

- [ ] Leer `data/cruda/ml-32m/hf-data-url.json` y descargar los archivos desde Hugging Face con caché local en `src/data.py`.
- [ ] Describir dimensiones, tipos de variables, valores faltantes y duplicados.
- [ ] Calcular la **dispersión** de la matriz usuario–película (porcentaje de celdas observadas y vacías).
- [ ] Analizar la distribución de calificaciones y la **cola larga de popularidad**: calcular exactamente qué porcentaje de las calificaciones concentra el 10 % de las películas más vistas.
- [ ] Explorar actividad por usuario, distribución por género y patrones temporales por `hora` y `dia_semana` (y `franja_horaria`).
- [ ] Definir y justificar umbrales de filtrado (y muestreo, si aplica por RAM en Colab) usando `RANDOM_SEED = 42`.
- [ ] Ejecutar la **partición temporal** (`train`, `train_sub`, `val`, `test`), cuantificar usuarios y películas en *cold start* y guardar `data/procesado/` + `metadata_split.json`.
- [ ] Exportar e interpretar al menos 4 gráficos en `outputs/figures/`: `fig01_distribucion_ratings.png`, `fig02_cola_larga_popularidad.png`, `fig03_actividad_usuarios_generos.png` y `fig04_patrones_temporales.png`, más `outputs/tables/tab01_resumen_datos_split.csv`.

**Checklist de informe (redactar con palabras propias):**

- [ ] Introducción breve del informe.
- [ ] **A4:** por qué Netflix y YouTube dejaron de centrarse en predecir calificaciones (ruido en valoraciones y límites del `RMSE`).
- [ ] **A6:** variables de contexto del caso, cómo cambian la recomendación, cuáles existen en MovieLens y cuáles faltan.
- [ ] Sección **Parte B** con interpretaciones de tus gráficos y trazabilidad de GroupLens / cita APA de Harper y Konstan (2015).

**Prompt listo para tu agente de IA:**

```text
Actúa como ingeniero de datos en Python. Lee primero README.md, GUIA_EQUIPO_IA.md y data/cruda/ml-32m/hf-data-url.json antes de escribir código.

Mi rol es I3 (Datos y EDA, rama feat/eda). SOLO puedes crear o editar:
- src/data.py
- notebooks/01_eda.ipynb
- salidas bajo outputs/figures/fig01–fig04*.png y outputs/tables/tab01*.csv

Restricciones obligatorias:
1. El notebook se edita en VS Code y se ejecuta en kernel remoto de Google Colab (NO agregues jupyterlab a pyproject.toml). Incluye la celda inicial estándar de la sección 3 de GUIA_EQUIPO_IA.md.
2. Descarga MovieLens 32M directamente desde las URLs reales de data/cruda/ml-32m/hf-data-url.json con caché para no re-descargar si ya existe el archivo.
3. No construyas matrices densas ni copies archivos grandes al repo; usa tipos compactos (int32, float32, int8) y scipy.sparse cuando corresponda. Si ml-32m requiere filtrado o muestreo reproducible para que Colab trabaje cómodo (p. ej. mínimo de interacciones por usuario/ítem o muestra fija de usuarios con RANDOM_SEED = 42), impleméntalo como parámetro configurable, documenta su impacto y ofrece también la opción de generar data/procesado/dev_sample/.
4. Implementa exactamente las firmas de src/data.py y el esquema de data/procesado/ definidos en la sección 4 de GUIA_EQUIPO_IA.md (incluyendo train, train_sub, val, test, movies_clean y metadata_split.json).
5. Usa partición estrictamente temporal (TRAIN_QUANTILE = 0.80, VAL_QUANTILE = 0.80) y reporta cuántos usuarios y películas de test quedan en arranque en frío (cold start) respecto a train.
6. En notebooks/01_eda.ipynb cubre toda la Parte B: dimensiones, tipos, nulos, duplicados, dispersión de la matriz usuario–película, distribución de ratings, cola larga (% de calificaciones del 10 % de películas más vistas), actividad por usuario y género, y patrones por hora y día de la semana. Genera y guarda 4 gráficos claros en español a 300 dpi (fig01 a fig04) más tab01_resumen_datos_split.csv, dejando breves comentarios interpretativos basados únicamente en las salidas ejecutadas.

Primero muéstrame las claves que encontraste en hf-data-url.json y tu plan de filtrado/memoria antes de editar los archivos.
```

**Criterios de terminado (*Definition of Done*):** `src/data.py` importa sin errores, `01_eda.ipynb` corre de arriba abajo en Colab sin intervención manual, los `.parquet` cumplen exactamente tipos/columnas del contrato, los 4 PNG y `tab01` están guardados en la rama y `git status` no muestra CSV/Parquet rastreados.

### 5.2 Integrante I1 — Cruz Zuta Enoc Nehemías (Modelado y Experimentación)

**Rama:** `feat/modelos` · **Exposición:** 3.5 min

**Checklist técnico (Parte C — 3 pts C1–C4 + parte de 1 pt C5):**

- [ ] Implementar en `src/models.py` la clase base `BaseRecommender` y los 5 modelos: `PopularityRecommender`, `ItemKNNRecommender`, `MatrixFactorizationRecommender`, `HybridRecommender` y `ContextualReranker`.
- [ ] Garantizar similitud coseno **dispersa** en Item-KNN (top-`k` vecinos por ítem, sin densificar la matriz ítem × ítem completa si no cabe en RAM).
- [ ] Justificar experimentalmente en `val.parquet` (entrenando en `train_sub.parquet`) los hiperparámetros:
  - `k` en Item-KNN (p. ej. probar 3–4 valores).
  - Número de factores latentes en Factorización de matrices (SVD truncado / ALS).
  - Pesos de combinación del modelo híbrido sobre puntuaciones normalizadas por usuario.
  - Pesos `alpha`, `beta` y `gamma` (`alpha + beta + gamma = 1.0`) del re-ranking contextual (modelo + popularidad + afinidad de género por `franja_horaria`), operando sobre un `candidate_pool` (p. ej. 100–200 ítems).
- [ ] Exportar `outputs/tables/tab02_tuning_hiperparametros.csv`, `outputs/tables/best_params.json` y `outputs/figures/fig05_tuning_modelos.png`.
- [ ] No tocar `test.parquet` durante la selección de hiperparámetros.

**Checklist de informe (redactar con palabras propias):**

- [ ] **A1:** por qué Netflix adopta un enfoque híbrido en lugar de un único algoritmo como aprendizaje profundo (ventajas y riesgos).
- [ ] **A5:** qué significa «aprender a clasificar», por qué el top-N se trata como problema de clasificación y por qué se mezcla con popularidad.
- [ ] **A8:** comparación Netflix vs. YouTube y por qué entornos distintos llevan a elecciones técnicas distintas.
- [ ] Sección **Parte C** justificando cada modelo, la normalización, el tamaño de `k`, los factores latentes y los pesos elegidos.

**Prompt listo para tu agente de IA:**

```text
Actúa como científico de datos especialista en sistemas de recomendación. Lee primero README.md, GUIA_EQUIPO_IA.md y src/data.py antes de escribir código.

Mi rol es I1 (Modelado y Experimentación, rama feat/modelos). SOLO puedes crear o editar:
- src/models.py
- notebooks/02_experimentos.ipynb
- salidas bajo outputs/figures/fig05*.png, outputs/tables/tab02*.csv y outputs/tables/best_params.json

Restricciones obligatorias:
1. El notebook se edita en VS Code y se ejecuta en kernel remoto de Google Colab (NO agregues jupyterlab). Usa la celda inicial estándar de la sección 3 de GUIA_EQUIPO_IA.md y carga los datos mediante src/data.py (si aún no están en disco temporal, descárgalos desde Hugging Face con las funciones de I3).
2. Implementa exactamente la interfaz BaseRecommender y las 5 clases definidas en la sección 4.3 de GUIA_EQUIPO_IA.md: PopularityRecommender, ItemKNNRecommender, MatrixFactorizationRecommender, HybridRecommender y ContextualReranker.
3. Todo debe ser eficiente en memoria para Colab (matrices scipy.sparse CSR/CSC, operaciones por lotes de usuarios, candidate_pool de 100 a 200 candidatos para híbrido y re-ranking, sin convertir matrices completas a densas) y reproducible con RANDOM_SEED = 42.
4. Para evitar fuga de datos, realiza TODO el tuning en train_sub.parquet evaluando sobre val.parquet; NO uses test.parquet en este notebook. Reutiliza src/metrics.py si ya existe en la rama o funciones auxiliares equivalentes alineadas a la sección 4.4 sin duplicar lógica innecesaria.
5. En predict_ratings (Item-KNN y Factorización), acota las predicciones a [0.5, 5.0] y define un fallback explícito (p. ej. sesgo de usuario/ítem o media global de train) para pares sin vecinos o desconocidos.
6. En HybridRecommender normaliza las puntuaciones por usuario (protegiendo divisiones por cero) antes de ponderar. En ContextualReranker calcula afinidad de género por franja_horaria exclusivamente sobre el conjunto de entrenamiento y reordena con alpha * model_norm + beta * pop_norm + gamma * context_norm (sumando 1.0).
7. En notebooks/02_experimentos.ipynb ejecuta pruebas acotadas para justificar k, número de factores latentes, pesos del híbrido y (alpha, beta, gamma). Guarda tab02_tuning_hiperparametros.csv, best_params.json y fig05_tuning_modelos.png (300 dpi, en español).

Primero verifica qué contiene src/data.py (y si existe dev_sample/) y preséntame la grilla de hiperparámetros propuesta estimando costo de memoria y tiempo en Colab.
```

**Criterios de terminado (*Definition of Done*):** los 5 modelos cumplen el contrato `BaseRecommender`, `recommend()` devuelve exactamente `['userId', 'movieId', 'score', 'rank']` sin ítems ya vistos ni duplicados dentro del mismo usuario, `best_params.json` está versionado y `test.parquet` nunca se usó para ajustar parámetros.

### 5.3 Integrante I2 — López Llaja Abel Ricardo (Evaluación, Página de Inicio e Integración)

**Rama:** `feat/evaluacion` · **Exposición:** 3.5 min

**Checklist técnico (Partes D y E — 3 pts D + parte de 1 pt E):**

- [ ] Implementar `src/metrics.py`: `rmse`, `mae`, `evaluate_ranking` (`Precision@10`, `Recall@10`, `NDCG@10` con `rating >= 4.0`, más cobertura de catálogo opcional) y `evaluate_models`.
- [ ] Implementar `src/homepage.py`: `select_sample_users` (3 perfiles: actividad alta, moderada y baja en `train`), `build_user_homepage` (3 o 4 filas de 10 películas: *Mejores selecciones*, *Populares*, *Su género favorito* y *Novedades*, excluyendo vistas en `train` y **sin repetir títulos entre filas**) y `validate_no_duplicates`.
- [ ] Armar `notebooks/03_caso_netflix.ipynb` limpio, narrado en Markdown y ejecutable de principio a fin (importando `src/data.py`, `src/models.py`, `src/metrics.py`, `src/homepage.py` y leyendo `outputs/tables/best_params.json`).
- [ ] Exportar `outputs/tables/tab03_comparacion_modelos.csv`, `outputs/figures/fig06_comparacion_metricas.png` y las tablas de las 3 páginas de inicio (`outputs/tables/tab04_homepage_alto.csv`, `tab04_homepage_moderado.csv`, `tab04_homepage_bajo.csv`).
- [ ] Analizar explícitamente: si los modelos quedan ordenados igual en `RMSE` que en ranking, qué tan difícil es superar la línea base de popularidad y qué aportan el híbrido y el re-ranking.
- [ ] Diseñar (sin ejecutar) la **prueba A/B**: hipótesis nula y alternativa, asignación de grupos (control vs. tratamiento), métrica principal y métricas de guarda, tamaño/duración estimados (con supuestos claros), riesgos (efecto novedad, contaminación, sesgo de popularidad) y conexión con el ciclo *offline–online*.
- [ ] Justificar el orden de las filas para cada uno de los 3 perfiles y reflexionar qué cambiaría si existiera la variable **dispositivo**.

> **Cómo avanzar sin esperar a I1:** desarrolla y prueba `src/metrics.py` y `src/homepage.py` con un recomendador *dummy* o por popularidad simple; cuando I1 integre `src/models.py` y `best_params.json`, solo conectas las instancias finales en `03_caso_netflix.ipynb`.

**Checklist de informe (redactar con palabras propias):**

- [ ] **A2:** frase «todo es una recomendación» y análisis de la Figura 2 (tipos de filas y señales que las alimentan).
- [ ] **A3:** problemas de optimización de toda la página en la Figura 3 (repetición y orden) y por qué no basta un buen predictor.
- [ ] **A7:** procedimiento *fuera de línea–en línea* y papel de cada fase.
- [ ] Secciones **Parte D** y **Parte E**, además de la maquetación final del informe PDF (máximo **12 páginas sin anexos**).

**Prompt listo para tu agente de IA:**

```text
Actúa como ingeniero de machine learning enfocado en evaluación de sistemas de recomendación. Lee primero README.md, GUIA_EQUIPO_IA.md y los módulos disponibles en src/ antes de escribir código.

Mi rol es I2 (Evaluación, Página de Inicio e Integración final, rama feat/evaluacion). SOLO puedes crear o editar:
- src/metrics.py
- src/homepage.py
- notebooks/03_caso_netflix.ipynb
- salidas bajo outputs/figures/fig06*.png y outputs/tables/tab03–tab04*.csv

Restricciones obligatorias:
1. Los notebooks se editan en VS Code y se ejecutan en kernel remoto de Google Colab (NO agregues jupyterlab). Incluye la celda inicial estándar de la sección 3 de GUIA_EQUIPO_IA.md.
2. Implementa exactamente las firmas de src/metrics.py y src/homepage.py descritas en las secciones 4.4 y 4.5 de GUIA_EQUIPO_IA.md.
3. En evaluate_ranking implementa Precision@10, Recall@10 y NDCG@10 con ganancias binarias (rating >= 4.0) usando la fórmula estándar de DCG/IDCG con log2(rank + 1). Evalúa solo usuarios presentes en train con al menos un positivo en test, reportando n_eval_users y opcionalmente catalog_coverage. Incluye una prueba unitaria rápida (asserts) con un ejemplo pequeño a mano para verificar que las métricas son exactas.
4. En src/homepage.py selecciona 3 usuarios reales de train (perfil alto, moderado y bajo con umbrales cuantitativos explícitos) y construye 4 filas de 10 películas: Mejores selecciones, Populares, Su género favorito (<género>) y Novedades (aproximada por anio más reciente con buen respaldo). Ningún movieId puede repetirse entre filas ni haber sido calificado por el usuario en train. Verifica esto con assert validate_no_duplicates(homepage).
5. Permite parametrizar row_order para adaptar el orden de las filas al perfil de cada usuario (p. ej. priorizar Populares/Novedades en el usuario con menos historial y Mejores selecciones/Género favorito en el más activo).
6. Si src/models.py o outputs/tables/best_params.json aún no existen, implementa una prueba local mínima con recomendaciones simuladas para validar metrics.py y homepage.py sin bloquear el avance; si ya existen, arma notebooks/03_caso_netflix.ipynb integrando todo de principio a fin (Partes B a E resumidas y limpias) con semilla fija RANDOM_SEED = 42.
7. Exporta tab03_comparacion_modelos.csv, fig06_comparacion_metricas.png (300 dpi, en español, comparando error y ranking) y tab04_homepage_{alto,moderado,bajo}.csv. Deja celdas Markdown claras con espacios guiados para redactar la interpretación y el diseño de la prueba A/B con nuestros números reales.

Primero comprueba qué archivos de src/ y outputs/tables/ ya están listos en el repositorio y dime si trabajarás en modo integración completa o en modo paralelo con datos de prueba.
```

**Criterios de terminado (*Definition of Done*):** las aserciones de `metrics.py` y `validate_no_duplicates()` pasan, `03_caso_netflix.ipynb` se ejecuta completo en una sesión limpia de Colab (si el aula virtual solo acepta subir un `.ipynb` suelto, verificar que la celda bootstrap clone el repo público correctamente o consolidar `src/` solo en la copia de entrega), y las tablas/figuras finales están respaldadas en `outputs/`.

## 6. Orden de trabajo, flujo Git y mapa de rúbrica

### Secuencia recomendada

1. **Hito 1 (I3):** libera `src/data.py`, `notebooks/01_eda.ipynb`, esquema en `data/procesado/` (y `dev_sample/` si aplica) y hace PR a `main`.
2. **Hito 2 (I1 e I2 en paralelo):** I1 desarrolla `src/models.py` + `02_experimentos.ipynb` (`best_params.json`); I2 desarrolla `src/metrics.py` + `src/homepage.py` y el borrador de diseño A/B.
3. **Hito 3 (I2 con apoyo de I1 e I3):** fusiona `main`, integra y ejecuta `notebooks/03_caso_netflix.ipynb` de principio a fin, exporta `tab03`, `tab04` y `fig06`.
4. **Hito 4 (todo el equipo):** redactan **Parte F** (conclusiones, limitaciones y mejoras), completan el **anexo de uso de IA**, arman el PDF final (máx. 12 págs. sin anexos), diseñan `slides/` y ensayan los 10 minutos.

### Comandos Git básicos

```bash
# Crear tu rama desde main actualizado
git checkout main && git pull origin main
git checkout -b feat/mi-frente

# Traer cambios nuevos de tus compañeros
git fetch origin && git merge origin/main

# Subir solo código, notebooks y salidas ligeras (verificar antes que no haya CSV/Parquet)
git status
git add src/ notebooks/ outputs/
git commit -m "Implementar modulo y analisis de mi frente"
git push -u origin feat/mi-frente
```

### Mapa rápido con la rúbrica (20 puntos)

| Criterio | Puntos | Responsable principal |
| :--- | :---: | :--- |
| Parte A — Análisis conceptual del caso (máx. 2 págs.) | 2 | I3 (A4, A6) · I1 (A1, A5, A8) · I2 (A2, A3, A7) |
| Parte B — Preparación y exploración de datos | 3 | I3 |
| Parte C (1–4) — Modelado y justificación | 3 | I1 |
| Parte D — Evaluación, métricas y diseño A/B | 3 | I2 |
| Partes C5 y E — Re-ranking contextual y página de inicio | 1 | I1 (C5) · I2 (E) |
| Parte F — Conclusiones, limitaciones y mejoras | 2 | Todo el equipo |
| Comunicación — Informe PDF (APA) y sustentación oral | 2 | Maquetación I2 · Exposición y defensa: los 3 |
| Coevaluación individual confidencial | 4 | Cada integrante |

## 7. Uso responsable de IA, defensa oral y anexo obligatorio

El enunciado del curso permite utilizar herramientas de IA para escribir texto o código **con dos condiciones**: declararlo explícitamente en un **anexo** del informe y que **cada integrante pueda explicar y defender cualquier parte del trabajo**.

- **Regla de oro para el informe:** usa la IA para revisar claridad o estructurar borradores, pero reescribe con palabras propias las respuestas conceptuales (Partes A y F) y verifica que cada cifra citada coincida exactamente con `outputs/tables/`.
- **Regla de oro para el código:** antes de hacer commit, pídele a tu agente que te explique en 5 líneas cualquier función que no domines y prueba el caso límite en Colab (no subas código sin ejecutar).

### Plantilla de registro para el Anexo de Uso de IA

Cada integrante debe ir llenando esta tabla mientras avanza (no al final):

| Integrante | Herramienta / agente | Fecha | Parte o archivo | Qué se hizo con IA | Cómo se verificó o modificó |
| :--- | :--- | :--- | :--- | :--- | :--- |
| I3 | [Nombre del agente] | [YYYY-MM-DD] | `src/data.py` | [Resumen breve de la ayuda] | [Pruebas ejecutadas y ajustes manuales] |
| I1 | [Nombre del agente] | [YYYY-MM-DD] | `src/models.py` | [Resumen breve de la ayuda] | [Pruebas ejecutadas y ajustes manuales] |
| I2 | [Nombre del agente] | [YYYY-MM-DD] | `src/metrics.py` | [Resumen breve de la ayuda] | [Pruebas ejecutadas y ajustes manuales] |

### Preguntas que los 3 integrantes deben dominar para la sustentación (5 min)

1. ¿Por qué dividieron los datos de forma **temporal** en lugar de aleatoria, y qué problemas de fuga evita?
2. ¿Cómo manejaron el **arranque en frío** (*cold start*) de usuarios y películas nuevos que aparecen solo en `test`?
3. ¿Qué decisiones de filtrado, muestreo o matrices dispersas tomaron para trabajar con `ml-32m` dentro de la RAM de Colab?
4. ¿Por qué `RMSE` y las métricas de ranking (`Precision@10`, `Recall@10`, `NDCG@10`) pueden ordenar distinto a los modelos?
5. ¿Por qué definieron `rating >= 4.0` como interacción positiva y qué relación tiene con que Netflix abandonara las estrellas?
6. ¿Por qué es necesario **normalizar** las puntuaciones antes de mezclar Item-KNN y Factorización de matrices en el modelo híbrido?
7. ¿Qué aporta el **re-ranking** con popularidad y `franja_horaria` frente al modelo híbrido puro?
8. ¿Cómo garantizan que no haya **películas repetidas** en la página de inicio y qué cambiaría si MovieLens tuviera **dispositivo** y **progreso de visualización**?
