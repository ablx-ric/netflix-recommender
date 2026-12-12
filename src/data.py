"""Descarga, limpieza y partición temporal de MovieLens 32M (`ml-32m`).

Módulo del integrante I3 (Datos y EDA, rama `feat/eda`). Implementa el contrato
de `src/data.py` descrito en `docs/guia_equipo_ia.md` (sección 4.2) y produce el
esquema fijo de `data/procesado/` que consumen `src/models.py` y `src/metrics.py`.

Decisiones de memoria para 32 000 204 calificaciones (datos crudos):

- `ratings.csv` se lee por lotes (*chunks*) con tipos compactos
  (`int32`/`float32`/`int64`) para no duplicar el archivo completo en RAM.
- El filtrado por número mínimo de interacciones se aplica en una sola pasada
  (sin iterar) para no sobre-filtrar la cola larga.
- Las matrices usuario-ítem son `scipy.sparse.csr_matrix`; nunca se densifican.

Nota de contexto: los `timestamp` de MovieLens están en segundos UTC desde el
1 de enero de 1970. `fecha`, `hora` y `dia_semana` se derivan sin zona horaria
(*naive*), igual que en el enunciado del curso; por lo tanto `hora` es UTC y no
la hora local del usuario (limitación que se documenta en el informe).
"""

from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

# Constantes compartidas por el equipo (no modificar sin acuerdo grupal).
RANDOM_SEED = 42
POSITIVE_THRESHOLD = 4.0
TOP_K = 10
TRAIN_QUANTILE = 0.80
VAL_QUANTILE = 0.80

# Rutas por defecto del proyecto.
DEFAULT_URLS_PATH = Path("data/cruda/ml-32m/hf-data-url.json")
DEFAULT_RAW_DIR = Path("data/cruda/ml-32m")
DEFAULT_PROCESSED_DIR = Path("data/procesado")

# Columnas y tipos exactos del contrato de `data/procesado/`.
RATING_COLUMNS: tuple[str, ...] = (
    "userId",
    "movieId",
    "rating",
    "timestamp",
    "fecha",
    "hora",
    "dia_semana",
    "franja_horaria",
)
MOVIE_COLUMNS: tuple[str, ...] = ("movieId", "title", "genres", "anio")

# Franjas horarias fijas (hora en formato 0-23).
FRANJAS_HORARIAS: tuple[str, ...] = ("madrugada", "manana", "tarde", "noche")
_FRANJA_CORTES: tuple[int, ...] = (6, 12, 18)  # límites inferiores de cada franja

# Tipos compactos usados al leer el CSV.
_RATING_DTYPES: dict[str, str] = {
    "userId": "int32",
    "movieId": "int32",
    "rating": "float32",
    "timestamp": "int64",
}

__all__ = [
    "RANDOM_SEED",
    "POSITIVE_THRESHOLD",
    "TOP_K",
    "TRAIN_QUANTILE",
    "VAL_QUANTILE",
    "FRANJAS_HORARIAS",
    "load_hf_urls",
    "download_movielens",
    "ensure_movielens",
    "prepare_movies",
    "prepare_ratings",
    "temporal_split",
    "build_interaction_matrix",
    "save_processed",
    "load_processed",
    "summarize_splits",
]


def _texto(serie: pd.Series) -> pd.Series:
    """Convierte a texto usando el dtype de cadena nativo de cada versión de pandas.

    En pandas >= 3 el resultado es el dtype `str`; en pandas 2.x es `object`.
    Se usa en `franja_horaria`, `title` y `genres` para respetar el contrato sin
    romper la compatibilidad con el pandas preinstalado en Colab.
    """
    try:
        return serie.astype("str")
    except (TypeError, ValueError):  # pandas 2.x no reconoce el alias "str"
        return serie.astype(object)


def _franja_horaria(hora: pd.Series) -> pd.Series:
    """Mapea la hora (0-23) a `madrugada`, `manana`, `tarde` o `noche`."""
    codigos = np.digitize(hora.to_numpy(dtype=np.int16), _FRANJA_CORTES)
    categorica = pd.Categorical.from_codes(codigos, categories=list(FRANJAS_HORARIAS))
    return _texto(pd.Series(categorica, index=hora.index))


def add_temporal_features(ratings: pd.DataFrame) -> pd.DataFrame:
    """Agrega `fecha`, `hora`, `dia_semana` y `franja_horaria` a partir de `timestamp`.

    No modifica la entrada: devuelve una copia con las cuatro columnas nuevas y
    los tipos del contrato (`datetime64[ns]`, `int8`, `int8`, texto).
    """
    faltantes = {"timestamp"} - set(ratings.columns)
    if faltantes:
        raise KeyError(f"Faltan columnas obligatorias: {sorted(faltantes)}")

    datos = ratings.copy()
    fecha = pd.to_datetime(datos["timestamp"], unit="s").astype("datetime64[ns]")
    datos["fecha"] = fecha
    datos["hora"] = fecha.dt.hour.astype("int8")
    datos["dia_semana"] = fecha.dt.dayofweek.astype("int8")  # 0 = lunes
    datos["franja_horaria"] = _franja_horaria(datos["hora"])
    return datos


def load_hf_urls(json_path: Path | str = DEFAULT_URLS_PATH) -> dict[str, Any]:
    """Lee las URLs de Hugging Face desde `data/cruda/ml-32m/hf-data-url.json`.

    Devuelve el diccionario tal como está en el archivo (clave = nombre del
    archivo, valor = URL). Lanza `FileNotFoundError` con un mensaje claro si la
    ruta no existe, para no inventar URLs ni nombres de archivo.
    """
    ruta = Path(json_path)
    if not ruta.is_file():
        raise FileNotFoundError(
            f"No se encontró {ruta}. Ejecuta el notebook desde la raíz del repositorio."
        )
    urls = json.loads(ruta.read_text(encoding="utf-8"))
    if not isinstance(urls, dict) or not urls:
        raise ValueError(f"{ruta} no contiene un diccionario de URLs válido.")
    invalidas = [k for k, v in urls.items() if not (isinstance(v, str) and v.startswith("http"))]
    if invalidas:
        raise ValueError(f"URLs inválidas para: {invalidas}")
    return urls


def download_movielens(
    urls: dict[str, Any],
    dest_dir: Path | str,
    force: bool = False,
) -> dict[str, Path]:
    """Descarga los archivos de MovieLens desde Hugging Face con caché local.

    Si el archivo ya existe y `force=False` no se vuelve a descargar (caché), de
    modo que relanzar el notebook en Colab o en local es barato. La descarga se
    escribe primero en `<archivo>.part` y se renombra al terminar, para no dejar
    archivos incompletos como si fueran válidos.

    Parámetros
    ----------
    urls:
        Diccionario `{nombre_archivo: url}` devuelto por :func:`load_hf_urls`.
    dest_dir:
        Carpeta destino (por defecto `data/cruda/ml-32m`).
    force:
        Si es `True`, descarga de nuevo aunque el archivo exista.

    Devuelve
    --------
    dict[str, Path]
        Rutas locales de los archivos descargados o ya cacheados.
    """
    destino = Path(dest_dir)
    destino.mkdir(parents=True, exist_ok=True)
    rutas: dict[str, Path] = {}

    for nombre, url in urls.items():
        archivo = destino / nombre
        rutas[nombre] = archivo
        if archivo.is_file() and archivo.stat().st_size > 0 and not force:
            print(f"[caché] {nombre}: {archivo.stat().st_size / 1e6:.1f} MB ya descargados.")
            continue

        parcial = archivo.with_suffix(archivo.suffix + ".part")
        print(f"[descarga] {nombre} <- {url}")
        peticion = urllib.request.Request(url, headers={"User-Agent": "netflix-recommender/0.1"})
        inicio = time.time()
        with urllib.request.urlopen(peticion) as respuesta, parcial.open("wb") as salida:
            total = int(respuesta.headers.get("Content-Length") or 0)
            descargado = 0
            siguiente_aviso = 0.0
            while True:
                bloque = respuesta.read(1 << 20)  # 1 MB
                if not bloque:
                    break
                salida.write(bloque)
                descargado += len(bloque)
                if total and descargado / 1e6 >= siguiente_aviso:
                    print(f"  {nombre}: {descargado / 1e6:.0f}/{total / 1e6:.0f} MB", flush=True)
                    siguiente_aviso += 100
        parcial.replace(archivo)
        segundos = time.time() - inicio
        print(f"[ok] {nombre}: {archivo.stat().st_size / 1e6:.1f} MB en {segundos:.1f} s.")

    return rutas


def ensure_movielens(
    raw_dir: Path | str = DEFAULT_RAW_DIR,
    urls_path: Path | str = DEFAULT_URLS_PATH,
    force: bool = False,
) -> dict[str, Path]:
    """Atajo usado por los notebooks: carga las URLs y descarga lo que falte."""
    return download_movielens(load_hf_urls(urls_path), raw_dir, force=force)


def prepare_movies(movies_path: Path | str) -> pd.DataFrame:
    """Limpia el catálogo de películas y extrae el año de estreno.

    Columnas resultantes (contrato): `movieId` (`int32`), `title` (texto),
    `genres` (texto, géneros separados por `|`) y `anio` (`Int16`, admite nulos
    cuando el título no trae un año entre paréntesis).
    """
    ruta = Path(movies_path)
    if not ruta.is_file():
        raise FileNotFoundError(f"No se encontró el catálogo de películas: {ruta}")

    movies = pd.read_csv(ruta, usecols=list(MOVIE_COLUMNS[:3]))
    movies = movies.drop_duplicates(subset=["movieId"]).reset_index(drop=True)
    movies["movieId"] = movies["movieId"].astype("int32")
    movies["title"] = _texto(movies["title"]).str.strip()
    movies["genres"] = _texto(movies["genres"]).str.strip()

    # Año = último grupo de cuatro dígitos entre paréntesis al final del título.
    anio = movies["title"].str.extract(r"\((\d{4})\)\s*$", expand=False)
    movies["anio"] = pd.to_numeric(anio, errors="coerce").astype("Int16")
    return movies[list(MOVIE_COLUMNS)]


def _leer_ratings_por_lotes(
    ruta: Path,
    chunksize: int = 4_000_000,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Lee `ratings.csv` en lotes y acumula el perfilado de los datos crudos."""
    nulos = {columna: 0 for columna in _RATING_DTYPES}
    filas = 0
    ts_min: int | None = None
    ts_max: int | None = None
    lotes: list[pd.DataFrame] = []

    lector = pd.read_csv(
        ruta,
        usecols=list(_RATING_DTYPES),
        dtype=_RATING_DTYPES,
        chunksize=chunksize,
    )
    for lote in lector:
        filas += len(lote)
        for columna in _RATING_DTYPES:
            nulos[columna] += int(lote[columna].isna().sum())
        min_lote = int(lote["timestamp"].min())
        max_lote = int(lote["timestamp"].max())
        ts_min = min_lote if ts_min is None else min(ts_min, min_lote)
        ts_max = max_lote if ts_max is None else max(ts_max, max_lote)
        lotes.append(lote)

    ratings = pd.concat(lotes, ignore_index=True)
    del lotes

    perfil = {
        "filas_crudas": int(filas),
        "usuarios_crudos": int(ratings["userId"].nunique()),
        "peliculas_crudas": int(ratings["movieId"].nunique()),
        "nulos_por_columna": {k: int(v) for k, v in nulos.items()},
        "duplicados_usuario_pelicula": int(
            ratings.duplicated(subset=["userId", "movieId"]).sum()
        ),
        "fecha_min": pd.to_datetime(ts_min, unit="s").isoformat(),
        "fecha_max": pd.to_datetime(ts_max, unit="s").isoformat(),
        "valores_de_rating": [float(v) for v in np.sort(ratings["rating"].unique())],
        "memoria_mb": round(
            ratings.memory_usage(deep=True).sum() / 1e6, 1
        ),
    }
    return ratings, perfil


def sample_ratings_users(
    ratings: pd.DataFrame,
    sample_users: int,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Toma una muestra reproducible de usuarios (sin reemplazo).

    Se usa para `data/procesado/dev_sample/` y para que las pruebas de los
    modelos corran cómodas en Colab sin procesar los 32 millones de filas.
    Devuelve el subconjunto ordenado por `timestamp`.
    """
    disponibles = np.sort(ratings["userId"].unique())
    if sample_users >= len(disponibles):
        print(f"[muestra] se solicitan {sample_users} usuarios; hay {len(disponibles)}.")
        return ratings
    generador = np.random.default_rng(seed)
    elegidos = generador.choice(disponibles, size=int(sample_users), replace=False)
    muestra = ratings[ratings["userId"].isin(elegidos)]
    return muestra.sort_values("timestamp", kind="mergesort").reset_index(drop=True)


def prepare_ratings(
    ratings_path: Path | str,
    min_user_ratings: int = 20,
    min_item_ratings: int = 20,
    sample_users: int | None = None,
    seed: int = RANDOM_SEED,
    verbose: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Lee, limpia y filtra las calificaciones, y deriva las variables de contexto.

    Pasos
    -----
    1. Lectura por lotes con tipos compactos y perfilado de los datos crudos
       (filas, usuarios, películas, nulos, duplicados, rango temporal).
    2. Eliminación de pares `(userId, movieId)` duplicados conservando el último.
    3. Filtro por actividad mínima en una sola pasada: primero películas y luego
       usuarios. Con `min_item_ratings=20` se elimina la cola larga de ítems sin
       evidencia suficiente para estimar vecinos o factores latentes; el filtro
       de usuarios se aplica al final para garantizar el mínimo en la salida.
    4. Muestreo opcional y reproducible de usuarios (`sample_users`, `seed`).
    5. Orden cronológico y variables `fecha`, `hora`, `dia_semana`,
       `franja_horaria`.

    Devuelve
    --------
    (pd.DataFrame, dict)
        Calificaciones ordenadas por `timestamp` y diccionario con el perfil de
        los datos crudos y los filtros aplicados (para `metadata_split.json`).
    """
    ruta = Path(ratings_path)
    if not ruta.is_file():
        raise FileNotFoundError(f"No se encontró {ruta}. Descarga primero MovieLens.")

    inicio = time.time()
    if verbose:
        print(f"Leyendo {ruta.name} por lotes con tipos compactos...")
    ratings, perfil = _leer_ratings_por_lotes(ruta)
    filas_antes = len(ratings)
    if verbose:
        print(
            f"Perfil crudo: {perfil['filas_crudas']:,} filas, "
            f"{perfil['usuarios_crudos']:,} usuarios, "
            f"{perfil['peliculas_crudas']:,} películas, "
            f"{perfil['memoria_mb']:.0f} MB en RAM."
        )

    if perfil["duplicados_usuario_pelicula"] > 0:
        ratings = ratings.sort_values("timestamp").drop_duplicates(
            subset=["userId", "movieId"], keep="last"
        )

    if min_item_ratings and min_item_ratings > 0:
        conteo_items = ratings["movieId"].value_counts()
        items_validos = conteo_items.index[conteo_items >= min_item_ratings]
        ratings = ratings[ratings["movieId"].isin(items_validos)]
        if verbose:
            print(
                f"Filtro de películas (>={min_item_ratings} calificaciones): "
                f"{perfil['peliculas_crudas']:,} -> {len(items_validos):,}"
            )

    if min_user_ratings and min_user_ratings > 0:
        conteo_usuarios = ratings["userId"].value_counts()
        usuarios_validos = conteo_usuarios.index[conteo_usuarios >= min_user_ratings]
        ratings = ratings[ratings["userId"].isin(usuarios_validos)]
        if verbose:
            print(
                f"Filtro de usuarios (>={min_user_ratings} calificaciones): "
                f"{perfil['usuarios_crudos']:,} -> {len(usuarios_validos):,}"
            )

    muestreados = None
    if sample_users is not None and sample_users > 0:
        ratings = sample_ratings_users(ratings, sample_users, seed=seed)
        muestreados = np.sort(ratings["userId"].unique())
        if verbose:
            print(f"Muestra reproducible de {len(muestreados):,} usuarios (semilla {seed}).")

    ratings = ratings.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    ratings = add_temporal_features(ratings)

    info: dict[str, Any] = {
        **perfil,
        "filas_filtradas": int(len(ratings)),
        "usuarios_filtrados": int(ratings["userId"].nunique()),
        "peliculas_filtradas": int(ratings["movieId"].nunique()),
        "rating_medio_filtrado": round(float(ratings["rating"].mean()), 4),
        "porcentaje_filas_conservadas": round(100 * len(ratings) / filas_antes, 2),
        "filtros": {
            "min_user_ratings": int(min_user_ratings),
            "min_item_ratings": int(min_item_ratings),
            "usuarios_descartados": int(perfil["usuarios_crudos"] - ratings["userId"].nunique()),
            "peliculas_descartadas": int(perfil["peliculas_crudas"] - ratings["movieId"].nunique()),
            "usuario_muestra": None if muestreados is None else int(len(muestreados)),
            "seed": int(seed),
            "justificacion": (
                "Películas con <20 calificaciones en 28 años no aportan evidencia "
                "suficiente para estimar vecinos (Item-KNN) ni factores latentes, y "
                "desaparecen casi por completo tras la partición temporal. El umbral "
                "de usuarios replica el mínimo de 20 que GroupLens ya exige y evita "
                "matrices con filas casi vacías."
            ),
        },
    }
    if verbose:
        print(
            f"Listo: {len(ratings):,} filas, {info['usuarios_filtrados']:,} usuarios, "
            f"{info['peliculas_filtradas']:,} películas en {time.time() - inicio:.1f} s."
        )
    return ratings, info

def _cold_start(referencia: pd.DataFrame, nuevo: pd.DataFrame) -> dict[str, Any]:
    """Cuantifica usuarios/películas de `nuevo` ausentes en `referencia`.

    Distingue si el par quedó sin historial por el usuario, por la película o por
    ambos: con una partición temporal global, la causa dominante suele ser el
    recambio de cohortes de usuarios y no el estreno de películas.
    """
    usuarios_ref = pd.unique(referencia["userId"])
    items_ref = pd.unique(referencia["movieId"])
    usuarios_ok = nuevo["userId"].isin(usuarios_ref)
    items_ok = nuevo["movieId"].isin(items_ref)
    pares = ~usuarios_ok | ~items_ok
    ambos = usuarios_ok & items_ok
    total = len(nuevo)
    return {
        "usuarios_nuevos": int(np.setdiff1d(pd.unique(nuevo["userId"]), usuarios_ref).size),
        "peliculas_nuevas": int(np.setdiff1d(pd.unique(nuevo["movieId"]), items_ref).size),
        "usuarios_con_historial": int(nuevo.loc[usuarios_ok, "userId"].nunique()),
        "peliculas_con_historial": int(nuevo.loc[items_ok, "movieId"].nunique()),
        "pares_afectados": int(pares.sum()),
        "porcentaje_pares_afectados": round(100 * float(pares.mean()), 3) if total else 0.0,
        "pares_con_usuario_conocido": int(usuarios_ok.sum()),
        "pares_con_pelicula_conocida": int(items_ok.sum()),
        "pares_con_ambos_conocidos": int(ambos.sum()),
        "porcentaje_pares_con_ambos_conocidos": round(100 * float(ambos.mean()), 3) if total else 0.0,
    }


def temporal_split(
    ratings: pd.DataFrame,
    train_quantile: float = TRAIN_QUANTILE,
    val_quantile: float = VAL_QUANTILE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Divide las interacciones de forma estrictamente temporal (sin fuga de datos).

    - `test`: 20 % más reciente del total.
    - `train`: 80 % más antiguo del total.
    - `train_sub` / `val`: 80 % / 20 % más antiguo / reciente dentro de `train`,
      para ajustar hiperparámetros sin tocar `test`.

    Los cortes se calculan con cuantiles sobre `fecha` (segundos UTC), igual que
    en el enunciado. Devuelve los cuatro DataFrames y un diccionario de
    metadatos con fechas de corte, conteos y arranque en frío (`cold start`).
    """
    if not 0.0 < train_quantile < 1.0 or not 0.0 < val_quantile < 1.0:
        raise ValueError("Los cuantiles deben estar en el intervalo abierto (0, 1).")
    faltantes = {"fecha", "timestamp", "userId", "movieId"} - set(ratings.columns)
    if faltantes:
        raise KeyError(f"Faltan columnas obligatorias: {sorted(faltantes)}")

    ordenados = ratings.sort_values("timestamp", kind="mergesort")

    # El cuantil se calcula sobre los segundos enteros para que el corte sea una
    # fecha-hora limpia (sin microsegundos por interpolación lineal).
    corte_test = int(ordenados["timestamp"].quantile(train_quantile))
    train = ordenados[ordenados["timestamp"] <= corte_test].reset_index(drop=True)
    test = ordenados[ordenados["timestamp"] > corte_test].reset_index(drop=True)

    corte_val = int(train["timestamp"].quantile(val_quantile))
    train_sub = train[train["timestamp"] <= corte_val].reset_index(drop=True)
    val = train[train["timestamp"] > corte_val].reset_index(drop=True)

    total = len(ordenados)
    meta: dict[str, Any] = {
        "seed": RANDOM_SEED,
        "train_quantile": float(train_quantile),
        "val_quantile": float(val_quantile),
        "corte_test": pd.Timestamp(corte_test, unit="s").isoformat(),
        "corte_val": pd.Timestamp(corte_val, unit="s").isoformat(),
        "filas_train": int(len(train)),
        "filas_train_sub": int(len(train_sub)),
        "filas_val": int(len(val)),
        "filas_test": int(len(test)),
        "porcentaje_train": round(100 * len(train) / total, 3),
        "porcentaje_test": round(100 * len(test) / total, 3),
        "porcentaje_train_sub_sobre_train": round(100 * len(train_sub) / len(train), 3),
        "porcentaje_val_sobre_train": round(100 * len(val) / len(train), 3),
        "cold_start": {
            "val_respecto_train_sub": _cold_start(train_sub, val),
            "test_respecto_train": _cold_start(train, test),
        },
    }
    return train, train_sub, val, test, meta


def build_interaction_matrix(
    df: pd.DataFrame,
    user_to_idx: dict[int, int] | None = None,
    item_to_idx: dict[int, int] | None = None,
    value_col: str = "rating",
) -> tuple[csr_matrix, dict[int, int], dict[int, int]]:
    """Construye la matriz dispersa usuario-ítem (`float32`) sin densificarla.

    Si no se pasan los mapeos, se crean a partir de los identificadores
    presentes en `df` (ordenados). Los pares cuyo usuario o ítem no esté en el
    mapeo se descartan para no romper el índice (útil al proyectar `val`/`test`
    sobre el espacio de `train`).
    """
    if {"userId", "movieId"} - set(df.columns):
        raise KeyError("El DataFrame debe contener 'userId' y 'movieId'.")

    usuarios = np.sort(df["userId"].unique())
    items = np.sort(df["movieId"].unique())
    if user_to_idx is None:
        user_to_idx = {int(u): i for i, u in enumerate(usuarios)}
    if item_to_idx is None:
        item_to_idx = {int(i): j for j, i in enumerate(items)}

    filas = df["userId"].map(user_to_idx)
    columnas = df["movieId"].map(item_to_idx)
    validos = filas.notna() & columnas.notna()

    if value_col == "rating":
        datos = df.loc[validos, "rating"].to_numpy(dtype=np.float32)
    elif value_col in df.columns:
        datos = df.loc[validos, value_col].to_numpy(dtype=np.float32)
    else:
        datos = np.ones(int(validos.sum()), dtype=np.float32)

    matriz = csr_matrix(
        (
            datos,
            (
                filas[validos].to_numpy(dtype=np.int64),
                columnas[validos].to_numpy(dtype=np.int64),
            ),
        ),
        shape=(len(user_to_idx), len(item_to_idx)),
        dtype=np.float32,
    )
    matriz.sum_duplicates()
    matriz.sort_indices()
    return matriz, user_to_idx, item_to_idx


def _enforce_rating_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Fuerza columnas, orden y tipos exactos del contrato para una partición."""
    faltantes = set(RATING_COLUMNS) - set(df.columns)
    if faltantes:
        raise KeyError(f"La partición no cumple el contrato, faltan: {sorted(faltantes)}")

    datos = df.loc[:, list(RATING_COLUMNS)].copy()
    datos["userId"] = datos["userId"].astype("int32")
    datos["movieId"] = datos["movieId"].astype("int32")
    datos["rating"] = datos["rating"].astype("float32")
    datos["timestamp"] = datos["timestamp"].astype("int64")
    datos["fecha"] = pd.to_datetime(datos["fecha"]).astype("datetime64[ns]")
    datos["hora"] = datos["hora"].astype("int8")
    datos["dia_semana"] = datos["dia_semana"].astype("int8")
    datos["franja_horaria"] = _texto(datos["franja_horaria"])
    return datos.reset_index(drop=True)


def save_processed(
    splits: dict[str, pd.DataFrame],
    movies: pd.DataFrame,
    metadata: dict[str, Any],
    out_dir: Path | str = DEFAULT_PROCESSED_DIR,
) -> None:
    """Guarda particiones, catálogo y metadatos en `data/procesado/` (Parquet/JSON)."""
    destino = Path(out_dir)
    destino.mkdir(parents=True, exist_ok=True)

    esperadas = {"train", "train_sub", "val", "test"}
    faltantes = esperadas - set(splits)
    if faltantes:
        raise KeyError(f"Faltan particiones: {sorted(faltantes)}")

    for nombre in ("train", "train_sub", "val", "test"):
        tabla = _enforce_rating_schema(splits[nombre])
        tabla.to_parquet(destino / f"{nombre}.parquet", index=False)
        print(f"[guardado] {nombre}.parquet: {len(tabla):,} filas")

    catalogo = movies.loc[:, list(MOVIE_COLUMNS)].copy()
    catalogo["movieId"] = catalogo["movieId"].astype("int32")
    catalogo["title"] = _texto(catalogo["title"])
    catalogo["genres"] = _texto(catalogo["genres"])
    catalogo["anio"] = catalogo["anio"].astype("Int16")
    catalogo.to_parquet(destino / "movies_clean.parquet", index=False)
    print(f"[guardado] movies_clean.parquet: {len(catalogo):,} películas")

    metadatos = dict(metadata)
    metadatos["archivos"] = {
        "train": "train.parquet",
        "train_sub": "train_sub.parquet",
        "val": "val.parquet",
        "test": "test.parquet",
        "movies": "movies_clean.parquet",
    }
    metadatos["generado"] = pd.Timestamp.now().isoformat(timespec="seconds")
    (destino / "metadata_split.json").write_text(
        json.dumps(metadatos, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[guardado] metadata_split.json en {destino}")


def load_processed(processed_dir: Path | str = DEFAULT_PROCESSED_DIR) -> dict[str, Any]:
    """Carga las particiones, el catálogo y los metadatos ya procesados."""
    origen = Path(processed_dir)
    requeridos = [
        "train.parquet",
        "train_sub.parquet",
        "val.parquet",
        "test.parquet",
        "movies_clean.parquet",
        "metadata_split.json",
    ]
    ausentes = [archivo for archivo in requeridos if not (origen / archivo).is_file()]
    if ausentes:
        raise FileNotFoundError(
            f"Faltan archivos en {origen}: {ausentes}. Ejecuta primero 01_eda.ipynb."
        )

    datos: dict[str, Any] = {
        nombre: _enforce_rating_schema(pd.read_parquet(origen / f"{nombre}.parquet"))
        for nombre in ("train", "train_sub", "val", "test")
    }
    datos["movies"] = pd.read_parquet(origen / "movies_clean.parquet")
    datos["metadata"] = json.loads((origen / "metadata_split.json").read_text(encoding="utf-8"))
    return datos


def summarize_splits(
    splits: dict[str, pd.DataFrame],
    referencia: str = "train",
) -> pd.DataFrame:
    """Resume tamaño, densidad, fechas y arranque en frío de cada partición.

    Se usa para exportar `outputs/tables/tab01_resumen_datos_split.csv` y para
    verificar el contrato de tipos antes de entregar los datos al equipo.
    """
    # Acepta tanto {'train': df, ...} como el diccionario completo de load_processed().
    splits = {
        nombre: df
        for nombre, df in splits.items()
        if isinstance(df, pd.DataFrame) and {"userId", "movieId", "rating", "fecha"} <= set(df.columns)
    }
    if referencia not in splits:
        raise KeyError(f"La partición de referencia '{referencia}' no está disponible.")

    # Referencia de entrenamiento que corresponde a cada partición: `val` se
    # valida contra `train_sub` y `test` contra `train`; así el arranque en frío
    # de la tabla coincide con el de `metadata_split.json`.
    referencias = {
        "train": "train",
        "train_sub": "train",
        "val": "train_sub",
        "test": "train",
        "dev_train": "dev_train",
        "dev_train_sub": "dev_train",
        "dev_val": "dev_train_sub",
        "dev_test": "dev_train",
    }
    filas: list[dict[str, Any]] = []

    for nombre, df in splits.items():
        nombre_ref = referencias.get(nombre, referencia)
        ref = splits.get(nombre_ref, splits[referencia])
        usuarios_ref = pd.unique(ref["userId"])
        items_ref = pd.unique(ref["movieId"])
        usuarios_ok = df["userId"].isin(usuarios_ref)
        items_ok = df["movieId"].isin(items_ref)
        ambos = usuarios_ok & items_ok
        n_usuarios = int(df["userId"].nunique())
        n_items = int(df["movieId"].nunique())
        celdas = n_usuarios * n_items
        filas.append(
            {
                "particion": nombre,
                "filas": int(len(df)),
                "usuarios": n_usuarios,
                "peliculas": n_items,
                "rating_medio": round(float(df["rating"].mean()), 4),
                "positivos_rating_ge_4_pct": round(
                    100 * float((df["rating"] >= POSITIVE_THRESHOLD).mean()), 2
                ),
                "densidad_pct": round(100 * len(df) / celdas, 5) if celdas else 0.0,
                "usuarios_nuevos_vs_entrenamiento": int(
                    np.setdiff1d(pd.unique(df["userId"]), usuarios_ref).size
                ),
                "peliculas_nuevas_vs_entrenamiento": int(
                    np.setdiff1d(pd.unique(df["movieId"]), items_ref).size
                ),
                "usuarios_con_historial": int(df.loc[usuarios_ok, "userId"].nunique()),
                "pares_con_ambos_conocidos_pct": round(100 * float(ambos.mean()), 3),
                "pares_sin_historial_pct": round(100 * float((~ambos).mean()), 3),
                "fecha_min": pd.Timestamp(df["fecha"].min()).isoformat(),
                "fecha_max": pd.Timestamp(df["fecha"].max()).isoformat(),
            }
        )
    return pd.DataFrame(filas)
