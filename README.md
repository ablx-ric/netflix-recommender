# Proyecto Final — Minería de Datos I: Caso Netflix

Prototipo de sistema de recomendación de películas desarrollado para el curso **Minería de Datos I**, basado en el caso de estudio *Netflix: «Todo es una recomendación»*. El proyecto aplica sobre **MovieLens (`ml-32m`)** las principales lecciones publicadas por Netflix —enfoque híbrido, evaluación por ranking más allá de la predicción de estrellas, re-ranking con popularidad y contexto, y optimización de toda la página de inicio— sin buscar replicar su arquitectura propietaria.

## Alcance técnico

- **Preparación y partición temporal:** exploración de dispersión, cola larga y patrones por `hora` y `dia_semana` (derivados de `timestamp`), filtrado justificado y división cronológica (80 % más antiguo para entrenamiento y 20 % más reciente para prueba, con subconjunto de validación temporal para tuning) documentando el tratamiento de arranque en frío (*cold start*).
- **Modelos comparados:**
  1. **Línea base por popularidad:** top-N global (más calificadas o mejor calificadas con mínimo de votos).
  2. **Vecinos más cercanos (Item-KNN):** filtrado colaborativo basado en ítems con similitud coseno y elección justificada de `k`.
  3. **Factorización de matrices:** SVD truncado, ALS o equivalente, justificando el número de factores latentes.
  4. **Modelo híbrido:** combinación ponderada de las puntuaciones normalizadas de los modelos 2 y 3 (opcionalmente popularidad), ajustando pesos en validación.
  5. **Re-ranking con popularidad y contexto:** `score = α · modelo + β · popularidad + γ · afinidad_contextual` (p. ej., afinidad de género por franja horaria), justificando `α`, `β` y `γ`.
- **Evaluación offline y diseño A/B:** `RMSE` y `MAE` para los modelos que predicen calificación (2 y 3); `Precision@10`, `Recall@10` y `NDCG@10` para los 5 modelos usando `rating >= 4` como señal implícita positiva (cobertura y diversidad como métricas opcionales). Se incluye el diseño conceptual (sin ejecución) de una prueba A/B en línea.
- **Página de inicio:** armado de 3 a 4 filas de 10 películas (*Mejores selecciones*, *Populares*, *Su género favorito* y *Novedades*) para 3 perfiles de usuario distintos (actividad alta, moderada y baja), garantizando que no existan títulos repetidos entre filas y justificando su orden.

## Dataset y trazabilidad

Los archivos originales provienen de **MovieLens 32M (`ml-32m`)** de GroupLens Research (Universidad de Minnesota) y se alojan en un repositorio público propio en Hugging Face para que el **kernel de Google Colab** (y cualquier entorno remoto) pueda descargarlos directamente sin cargas manuales. Las URLs se centralizan en `data/cruda/ml-32m/hf-data-url.json`.

- **Uso preferente desde Hugging Face:** al ejecutar en Colab, los notebooks descargan y leen los archivos directamente desde Hugging Face en el almacenamiento temporal del runtime.
- **Nota de escala:** dado el volumen de `ml-32m`, el procesamiento emplea representaciones dispersas (`scipy.sparse`) y, de requerirse para entrenamiento o tuning dentro de la RAM disponible en Colab, una estrategia de filtrado o muestreo reproducible documentada en `01_eda.ipynb` y en el informe.
- **Limitaciones inherentes al dataset:** MovieLens no incluye **dispositivo de acceso** ni **progreso de visualización**, por lo que la fila *Seguir viendo* no es replicable y el impacto del dispositivo se analiza de forma conceptual.

## Estructura del proyecto

```text
netflix-recommender/
  pyproject.toml
  uv.lock
  .gitignore
  README.md                         # documentación general, reproducción y fuente original
  data/
    cruda/ml-32m/hf-data-url.json   # URLs de los archivos en repositorio público de Hugging Face
    procesado/                      # particiones train, val y test temporales (fuera de Git)
  src/
    __init__.py
    data.py                         # descarga desde HF, limpieza y corte temporal
    models.py                       # popularidad, item-KNN, SVD/ALS, híbrido y re-ranking
    metrics.py                      # RMSE, MAE, Precision@10, Recall@10 y NDCG@10
    homepage.py                     # armado de filas sin títulos repetidos
  notebooks/
    01_eda.ipynb                    # trabajo exploratorio y preparación (Parte B)
    02_experimentos.ipynb           # entrenamiento y ajuste de hiperparámetros (Parte C)
    03_caso_netflix.ipynb           # entregable final limpio y ejecutable (Partes B–E)
  outputs/
    figures/                        # gráficos exportados para el informe PDF
    tables/                         # tablas comparativas y recomendaciones de ejemplo
  report/                           # borrador, anexo de uso de IA y PDF final
  slides/                           # presentación para la sustentación
```

## Requisitos y ejecución

El proyecto se edita localmente en **VS Code** con la extensión de **Jupyter**, pero la ejecución principal de los notebooks se realiza sobre un **kernel remoto de Google Colab** (por eso `jupyterlab` no forma parte de las dependencias). El entorno con [`uv`](https://docs.astral.sh/uv/) incluye `ipykernel` únicamente como respaldo local y para mantener las dependencias registradas de forma reproducible.

### Clonar el repositorio

```bash
git clone https://github.com/ablx-ric/netflix-recommender.git
cd netflix-recommender
```

### Modo principal: VS Code con kernel de Google Colab (recomendado)

1. Abre la carpeta del proyecto en **VS Code** (con la extensión de **Jupyter** instalada).
2. Abre el notebook correspondiente y selecciona el **kernel de Google Colab** como intérprete.
3. Ejecuta la primera celda de preparación: en el runtime de Colab clona/actualiza este repositorio (para acceder a `src/` y `data/cruda/ml-32m/hf-data-url.json`), instala cualquier librería que no venga preinstalada y habilita la descarga directa de `ml-32m` desde Hugging Face.
4. Respalda los archivos generados en `outputs/figures/` y `outputs/tables/` antes de cerrar la sesión, ya que el disco de Colab es efímero.

### Modo respaldo: kernel local con `uv` (opcional)

Solo si necesitas correr pruebas rápidas sin conectarte a Colab:

```bash
uv sync
```

Luego abre el notebook en **VS Code** y elige el kernel de `.venv`.

### Orden de ejecución

Para reproducir el entregable completo con semilla aleatoria fija, ejecuta `notebooks/03_caso_netflix.ipynb` de principio a fin. Para revisar el desarrollo paso a paso: `01_eda.ipynb` → `02_experimentos.ipynb` → `03_caso_netflix.ipynb`.

## Equipo y distribución del trabajo

La guía original plantea 4 roles; al trabajar en un equipo de **3 integrantes**, la carga de código, análisis conceptual (preguntas **A1–A8**), redacción del informe y sustentación (10 minutos totales) se equilibró según el flujo del proyecto:

| ID | Integrante | Rol principal | Notebook y módulos `src/` | Informe y exposición |
| :--- | :--- | :--- | :--- | :--- |
| **I3** | Vásquez Rojas Davy Fabricio | Datos y exploración | `notebooks/01_eda.ipynb`, `src/data.py` | Introducción, **A4 y A6**, **Parte B** (mín. 4 gráficos interpretados) y referencias APA. Exposición: **3 min**. |
| **I1** | Cruz Zuta Enoc Nehemías | Modelado y tuning | `notebooks/02_experimentos.ipynb`, `src/models.py` | **A1, A5 y A8**, **Parte C** (modelos 1–5, justificación de `k`, factores latentes, pesos del híbrido y `α, β, γ`). Exposición: **3.5 min**. |
| **I2** | López Llaja Abel Ricardo | Evaluación, inicio e integración | `notebooks/03_caso_netflix.ipynb`, `src/metrics.py`, `src/homepage.py` | **A2, A3 y A7**, **Partes D y E** (comparativa RMSE vs. ranking, diseño prueba A/B, 3 páginas de inicio y reflexión de dispositivo) y maquetación del PDF. Exposición: **3.5 min**. |

### Coordinación para no bloquearse

1. **I3** publica primero `src/data.py` y el esquema fijo de `data/procesado/` (más una muestra pequeña de desarrollo si se trabaja sobre todo `ml-32m`).
2. En paralelo, **I1** arma los prototipos de `src/models.py` e **I2** implementa `src/metrics.py`, `src/homepage.py` y el diseño de la prueba A/B probando con predicciones de la línea base por popularidad.
3. Una vez validados los 5 modelos, **I2** integra y verifica la ejecución completa de `notebooks/03_caso_netflix.ipynb`.

### Responsabilidades compartidas

- **Parte F** del informe (conclusiones, limitaciones y próximos pasos).
- **Anexo de uso de IA** declarando de forma transparente qué tareas se apoyaron con herramientas de IA.
- Elaboración de `slides/` y ensayo grupal (todo el equipo domina el proyecto completo para los **5 minutos de preguntas**).
- Revisión cruzada mediante ramas separadas en Git (`feat/eda`, `feat/modelos`, `feat/evaluacion`) antes de integrar a `main`.
- **Coevaluación individual** confidencial.

## Entregables

- [ ] Notebook reproducible (`notebooks/03_caso_netflix.ipynb`) comentado, con semilla fija y ejecutable de principio a fin.
- [ ] Informe grupal en PDF (`report/`), máximo 12 páginas sin anexos (portada, introducción, Partes A–F, referencias APA y anexo de uso de IA).
- [ ] Presentación para sustentación oral (`slides/`, 10 min exposición + 5 min preguntas).
- [ ] Ficha confidencial de coevaluación por integrante.

## Referencias

- Amatriain, X. y Basilico, J. (2015). Recommender Systems in Industry: A Netflix Case Study. En F. Ricci, L. Rokach y B. Shapira (Eds.), *Recommender Systems Handbook* (2.ª ed., cap. 11). Springer.
- GroupLens Research. *MovieLens datasets*. Universidad de Minnesota. https://grouplens.org/datasets/movielens/
- Harper, F. M. y Konstan, J. A. (2015). The MovieLens Datasets: History and Context. *ACM Transactions on Interactive Intelligent Systems*, 5(4), art. 19. https://doi.org/10.1145/2827872
- Ricci, F., Rokach, L. y Shapira, B. (Eds.). (2015). *Recommender Systems Handbook* (2.ª ed.). Springer.