"""Modelos de recomendación del proyecto Caso Netflix (Parte C).

Módulo del integrante I1 (Modelado y experimentación, rama `feat/modelos`).
Implementa el contrato de `src/models.py` descrito en `docs/guia_equipo_ia.md`
(sección 4.3): todos los recomendadores heredan de :class:`BaseRecommender` y
`recommend()` devuelve exactamente las columnas `['userId', 'movieId', 'score',
'rank']`.

Modelos
-------
1. :class:`PopularityRecommender`: top-N global (conteo, conteo reciente o
   promedio bayesiano con mínimo de votos).
2. :class:`ItemKNNRecommender`: filtrado colaborativo ítem-ítem con similitud
   coseno ajustada (residuos sobre la línea base) dispersa, guardando solo los
   `k` vecinos más parecidos de cada película.
3. :class:`MatrixFactorizationRecommender`: línea base de sesgos + SVD truncado
   de los residuos (`sklearn.decomposition.TruncatedSVD`, semilla 42).
4. :class:`HybridRecommender`: mezcla ponderada de Item-KNN y factorización con
   normalización min-max por usuario sobre un conjunto de candidatos.
5. :class:`ContextualReranker`: reordena el *pool* del híbrido con
   `alpha * modelo + beta * popularidad + gamma * afinidad_contextual`, donde la
   afinidad es el gusto de género del usuario en su `franja_horaria`.

Decisiones de memoria (para `ml-32m` en Colab)
----------------------------------------------
- Matrices `scipy.sparse` en `float32`; nunca se densifica la matriz
  usuario-ítem ni la ítem-ítem completas.
- La similitud ítem-ítem se calcula por bloques de películas y de cada bloque
  solo se conservan los `k_max` vecinos; `with_k()` recorta a un `k` menor sin
  recalcular, lo que abarata el ajuste de hiperparámetros.
- El SVD se ajusta una vez con el máximo de factores; `with_factors()` toma los
  primeros `f` componentes (ordenados por valor singular).
- Las puntuaciones se calculan por lotes de usuarios (`batch_size`), de modo que
  solo existe en RAM un bloque denso de `batch_size × n_películas`.

Arranque en frío
----------------
Todos los modelos guardan la popularidad de `train` como *fallback*: un usuario
sin historial recibe el top de popularidad y un par con usuario o película
desconocidos recibe la predicción de la línea base (media global + sesgos
conocidos), acotada a `[0.5, 5.0]`.
"""

from __future__ import annotations

import copy
import time
from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD

# Constantes compartidas por el equipo (mismos valores que `src/data.py`).
RANDOM_SEED = 42
POSITIVE_THRESHOLD = 4.0
TOP_K = 10
RATING_MIN = 0.5
RATING_MAX = 5.0
FRANJAS_HORARIAS: tuple[str, ...] = ("madrugada", "manana", "tarde", "noche")
RECS_COLUMNS: list[str] = ["userId", "movieId", "score", "rank"]

__all__ = [
    "RANDOM_SEED",
    "POSITIVE_THRESHOLD",
    "TOP_K",
    "RECS_COLUMNS",
    "BaseRecommender",
    "PopularityRecommender",
    "ItemKNNRecommender",
    "MatrixFactorizationRecommender",
    "HybridRecommender",
    "ContextualReranker",
    "build_user_context",
    "build_models_from_params",
]


# ---------------------------------------------------------------------------
# Utilidades internas
# ---------------------------------------------------------------------------


def _batches(n: int, size: int) -> Iterator[slice]:
    """Genera cortes `[inicio, fin)` de tamaño `size` sobre `range(n)`."""
    for inicio in range(0, n, size):
        yield slice(inicio, min(inicio + size, n))


def _top_k_rows(scores: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Índices y valores de las `k` columnas mayores de cada fila, ordenados.

    Usa `argpartition` (O(n)) y ordena solo los `k` elegidos. Las celdas con
    `-inf` (ítems vistos o fuera de candidatos) quedan al final y se filtran
    después.
    """
    k = min(k, scores.shape[1])
    parte = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    valores = np.take_along_axis(scores, parte, axis=1)
    orden = np.argsort(-valores, axis=1, kind="stable")
    return np.take_along_axis(parte, orden, axis=1), np.take_along_axis(valores, orden, axis=1)


def _minmax_rows(scores: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Normaliza cada fila a [0, 1] usando solo las celdas de `mask`.

    Protegido contra división por cero: si todos los candidatos de un usuario
    tienen el mismo puntaje, reciben 0 (no aportan a la mezcla). Las celdas
    fuera de `mask` se devuelven como 0.
    """
    inf = np.float32(np.inf)
    minimo = np.where(mask, scores, inf).min(axis=1, keepdims=True)
    maximo = np.where(mask, scores, -inf).max(axis=1, keepdims=True)
    rango = maximo - minimo
    rango_seguro = np.where(rango > 0, rango, 1.0)
    salida = np.where(mask & (rango > 0), (scores - minimo) / rango_seguro, 0.0)
    return salida.astype(np.float32)


def _recs_frame(user_ids: np.ndarray, item_ids: np.ndarray, scores: np.ndarray) -> pd.DataFrame:
    """Arma el DataFrame de salida del contrato a partir de matrices `(n_users, k)`.

    Descarta celdas con puntaje `-inf` (sin candidatos suficientes) y numera el
    `rank` de 1 a k dentro de cada usuario.
    """
    n_users, k = item_ids.shape
    validos = np.isfinite(scores)
    rank = np.broadcast_to(np.arange(1, k + 1, dtype=np.int16), (n_users, k))
    usuarios = np.broadcast_to(user_ids.reshape(-1, 1), (n_users, k))
    df = pd.DataFrame(
        {
            "userId": usuarios[validos].astype(np.int32),
            "movieId": item_ids[validos].astype(np.int32),
            "score": scores[validos].astype(np.float32),
            "rank": rank[validos].astype(np.int16),
        }
    )
    # Si se descartó alguna celda intermedia, se renumera el rank sin huecos.
    if not validos.all():
        df["rank"] = (df.groupby("userId").cumcount() + 1).astype(np.int16)
    return df[RECS_COLUMNS]


def _empty_recs() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "userId": pd.Series(dtype=np.int32),
            "movieId": pd.Series(dtype=np.int32),
            "score": pd.Series(dtype=np.float32),
            "rank": pd.Series(dtype=np.int16),
        }
    )


def build_user_context(df: pd.DataFrame) -> dict[int, str]:
    """Devuelve la `franja_horaria` más frecuente de cada usuario en `df`.

    Sirve para simular el contexto del momento en que el usuario abre la
    aplicación. Al evaluar sobre `val` o `test` se usa la franja de las
    interacciones de ese periodo: es información que el sistema conoce al
    momento de recomendar (la hora de la petición), no el contenido que se va a
    predecir, por lo que no constituye fuga de datos.
    """
    if {"userId", "franja_horaria"} - set(df.columns):
        raise KeyError("Se requieren las columnas 'userId' y 'franja_horaria'.")
    conteo = df.groupby(["userId", "franja_horaria"], observed=True).size().reset_index(name="n")
    conteo = conteo.sort_values(["userId", "n", "franja_horaria"], ascending=[True, False, True])
    moda = conteo.drop_duplicates("userId")
    return {int(u): str(f) for u, f in zip(moda["userId"], moda["franja_horaria"])}


# ---------------------------------------------------------------------------
# Clase base
# ---------------------------------------------------------------------------


class BaseRecommender(ABC):
    """Interfaz común de todos los recomendadores del proyecto.

    Las subclases implementan `fit()` y `_score_batch()`; la clase base resuelve
    el mapeo de identificadores, la exclusión de películas vistas, el top-k por
    lotes y el *fallback* por popularidad para usuarios sin historial.
    """

    name: str = "base"
    supports_rating_prediction: bool = False

    def __init__(self, batch_size: int = 1024) -> None:
        self.batch_size = int(batch_size)
        self.is_fitted = False

    # -- contrato -----------------------------------------------------------

    @abstractmethod
    def fit(self, train_df: pd.DataFrame, movies_df: pd.DataFrame | None = None) -> "BaseRecommender":
        """Ajusta el modelo exclusivamente con `train_df`."""

    def predict_ratings(self, pairs_df: pd.DataFrame) -> np.ndarray:
        """Recibe DataFrame con ['userId', 'movieId'] y retorna array float32 en [0.5, 5.0]."""
        raise NotImplementedError(f"{self.name} no predice calificaciones explícitas.")

    def recommend(
        self,
        user_ids: Sequence[int],
        k: int = TOP_K,
        exclude_seen: bool = True,
        context: dict[int, str] | None = None,
    ) -> pd.DataFrame:
        """Retorna columnas exactas: ['userId', 'movieId', 'score', 'rank'] (rank de 1 a k)."""
        self._check_fitted()
        usuarios = np.asarray(pd.unique(np.asarray(user_ids, dtype=np.int64)))
        if usuarios.size == 0:
            return _empty_recs()

        idx = np.array([self.user_to_idx_.get(int(u), -1) for u in usuarios], dtype=np.int64)
        conocidos = idx >= 0
        partes: list[pd.DataFrame] = []

        pos_conocidos = np.flatnonzero(conocidos)
        for corte in _batches(len(pos_conocidos), self.batch_size):
            filas = idx[pos_conocidos[corte]]
            scores = self._score_batch(filas, context=context, user_ids=usuarios[pos_conocidos[corte]])
            if exclude_seen:
                self._mask_seen(scores, filas)
            top_idx, top_val = _top_k_rows(scores, k)
            partes.append(_recs_frame(usuarios[pos_conocidos[corte]], self.item_ids_[top_idx], top_val))

        if (~conocidos).any():
            partes.append(self._popularity_fallback(usuarios[~conocidos], k))

        recs = pd.concat(partes, ignore_index=True) if partes else _empty_recs()
        orden = pd.Series(np.arange(len(usuarios)), index=usuarios)
        recs = recs.assign(_o=recs["userId"].map(orden)).sort_values(["_o", "rank"], kind="stable")
        return recs.drop(columns="_o").reset_index(drop=True)

    # -- utilidades compartidas --------------------------------------------

    @abstractmethod
    def _score_batch(
        self,
        user_idx: np.ndarray,
        context: dict[int, str] | None = None,
        user_ids: np.ndarray | None = None,
    ) -> np.ndarray:
        """Puntajes densos `(len(user_idx), n_items)` en `float32` para un lote."""

    def _fit_index(self, train_df: pd.DataFrame) -> csr_matrix:
        """Crea los mapeos de ids, la matriz de calificaciones y la popularidad base."""
        faltantes = {"userId", "movieId", "rating"} - set(train_df.columns)
        if faltantes:
            raise KeyError(f"train_df no tiene las columnas {sorted(faltantes)}")
        self.user_ids_ = np.sort(train_df["userId"].unique()).astype(np.int64)
        self.item_ids_ = np.sort(train_df["movieId"].unique()).astype(np.int64)
        self.user_to_idx_ = {int(u): i for i, u in enumerate(self.user_ids_)}
        self.item_to_idx_ = {int(m): j for j, m in enumerate(self.item_ids_)}
        filas = np.searchsorted(self.user_ids_, train_df["userId"].to_numpy())
        columnas = np.searchsorted(self.item_ids_, train_df["movieId"].to_numpy())
        R = csr_matrix(
            (train_df["rating"].to_numpy(dtype=np.float32), (filas, columnas)),
            shape=(len(self.user_ids_), len(self.item_ids_)),
            dtype=np.float32,
        )
        R.sum_duplicates()
        R.sort_indices()
        self.R_ = R
        # Popularidad (número de calificaciones) para el fallback de arranque en frío.
        self.fallback_pop_ = np.bincount(columnas, minlength=len(self.item_ids_)).astype(np.float32)
        return R

    def _mask_seen(self, scores: np.ndarray, user_idx: np.ndarray) -> None:
        """Marca con `-inf` las películas que el usuario ya calificó en `train`."""
        sub = self.R_[user_idx]
        filas = np.repeat(np.arange(len(user_idx)), np.diff(sub.indptr))
        scores[filas, sub.indices] = -np.inf

    def _popularity_fallback(self, user_ids: np.ndarray, k: int) -> pd.DataFrame:
        """Top-k por número de calificaciones para usuarios sin historial."""
        top = np.argsort(-self.fallback_pop_, kind="stable")[:k]
        items = np.tile(self.item_ids_[top], (len(user_ids), 1))
        scores = np.tile(self.fallback_pop_[top], (len(user_ids), 1))
        return _recs_frame(user_ids.astype(np.int64), items, scores)

    def _pair_indices(self, pairs_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Índices internos de cada par (`-1` si el usuario o la película son nuevos)."""
        if {"userId", "movieId"} - set(pairs_df.columns):
            raise KeyError("pairs_df debe contener 'userId' y 'movieId'.")
        u = pairs_df["userId"].map(self.user_to_idx_).fillna(-1).to_numpy(dtype=np.int64)
        i = pairs_df["movieId"].map(self.item_to_idx_).fillna(-1).to_numpy(dtype=np.int64)
        return u, i

    def _check_fitted(self) -> None:
        if not self.is_fitted:
            raise RuntimeError(f"{self.name}: llama primero a fit().")

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r})"


# ---------------------------------------------------------------------------
# Línea base de sesgos (compartida por Item-KNN y factorización)
# ---------------------------------------------------------------------------


class _BiasBaseline:
    """Línea base `b_ui = mu + b_u + b_i` con sesgos regularizados.

    Se estima por mínimos cuadrados alternos (Koren, 2010): pocas iteraciones
    bastan para converger. La regularización encoge hacia 0 el sesgo de usuarios
    y películas con poca evidencia.
    """

    def __init__(self, reg_user: float = 15.0, reg_item: float = 10.0, n_iter: int = 3) -> None:
        self.reg_user = float(reg_user)
        self.reg_item = float(reg_item)
        self.n_iter = int(n_iter)

    def fit(self, R: csr_matrix) -> "_BiasBaseline":
        coo = R.tocoo()
        filas, columnas, r = coo.row, coo.col, coo.data.astype(np.float64)
        n_u, n_i = R.shape
        self.mu = float(r.mean())
        n_por_u = np.bincount(filas, minlength=n_u)
        n_por_i = np.bincount(columnas, minlength=n_i)
        bu = np.zeros(n_u)
        bi = np.zeros(n_i)
        for _ in range(self.n_iter):
            bi = np.bincount(columnas, r - self.mu - bu[filas], minlength=n_i) / (self.reg_item + n_por_i)
            bu = np.bincount(filas, r - self.mu - bi[columnas], minlength=n_u) / (self.reg_user + n_por_u)
        self.bu = bu.astype(np.float32)
        self.bi = bi.astype(np.float32)
        return self

    def residual_matrix(self, R: csr_matrix) -> csr_matrix:
        """Matriz dispersa de residuos `r_ui - b_ui` con el mismo patrón que `R`."""
        filas = np.repeat(np.arange(R.shape[0]), np.diff(R.indptr))
        datos = R.data - (self.mu + self.bu[filas] + self.bi[R.indices])
        return csr_matrix((datos.astype(np.float32), R.indices.copy(), R.indptr.copy()), shape=R.shape)

    def predict(self, u: np.ndarray, i: np.ndarray) -> np.ndarray:
        """Predicción base para pares; usuarios o películas desconocidos (`-1`) aportan sesgo 0."""
        pred = np.full(len(u), self.mu, dtype=np.float32)
        ku = u >= 0
        ki = i >= 0
        pred[ku] += self.bu[u[ku]]
        pred[ki] += self.bi[i[ki]]
        return pred


# ---------------------------------------------------------------------------
# 1. Popularidad
# ---------------------------------------------------------------------------


class PopularityRecommender(BaseRecommender):
    """Línea base no personalizada: el mismo top-N para todos.

    Métodos
    -------
    - `"count"`: número de calificaciones (las más vistas).
    - `"recent"`: número de calificaciones en los últimos `window_days` días de
      `train`. Útil con partición temporal, porque la popularidad cambia con
      los años y el corte de prueba es posterior al de entrenamiento.
    - `"bayes"`: promedio bayesiano (estilo IMDb) `v/(v+m)·R + m/(v+m)·C`, con
      `m = min_votes`; evita que una película con 3 votos de 5 estrellas
      encabece la lista.
    """

    supports_rating_prediction = False

    def __init__(
        self,
        method: str = "count",
        window_days: int | None = 365,
        min_votes: int = 100,
        batch_size: int = 4096,
    ) -> None:
        super().__init__(batch_size=batch_size)
        if method not in {"count", "recent", "bayes"}:
            raise ValueError("method debe ser 'count', 'recent' o 'bayes'.")
        self.method = method
        self.window_days = window_days
        self.min_votes = int(min_votes)
        sufijo = {"count": "conteo", "recent": f"reciente_{window_days}d", "bayes": f"bayes_m{min_votes}"}
        self.name = f"Popularidad ({sufijo[method]})"

    def fit(self, train_df: pd.DataFrame, movies_df: pd.DataFrame | None = None) -> "PopularityRecommender":
        self._fit_index(train_df)
        conteo = self.fallback_pop_.astype(np.float64)
        if self.method == "count":
            scores = conteo
        elif self.method == "recent":
            if "timestamp" not in train_df.columns:
                raise KeyError("El método 'recent' necesita la columna 'timestamp'.")
            limite = int(train_df["timestamp"].max()) - int(self.window_days) * 86_400
            recientes = train_df.loc[train_df["timestamp"] > limite, "movieId"].to_numpy()
            idx = np.searchsorted(self.item_ids_, recientes)
            scores = np.bincount(idx, minlength=len(self.item_ids_)).astype(np.float64)
            scores += conteo / (conteo.max() + 1.0)  # desempate por popularidad histórica
        else:
            suma = np.asarray(self.R_.sum(axis=0)).ravel()
            promedio = np.divide(suma, conteo, out=np.zeros_like(suma), where=conteo > 0)
            media_global = suma.sum() / conteo.sum()
            m = float(self.min_votes)
            scores = conteo / (conteo + m) * promedio + m / (conteo + m) * media_global
        self.item_scores_ = scores.astype(np.float32)
        self.is_fitted = True
        return self

    def _score_batch(self, user_idx, context=None, user_ids=None) -> np.ndarray:
        return np.tile(self.item_scores_, (len(user_idx), 1))

    def _popularity_fallback(self, user_ids: np.ndarray, k: int) -> pd.DataFrame:
        top = np.argsort(-self.item_scores_, kind="stable")[:k]
        items = np.tile(self.item_ids_[top], (len(user_ids), 1))
        scores = np.tile(self.item_scores_[top], (len(user_ids), 1))
        return _recs_frame(user_ids.astype(np.int64), items, scores)


# ---------------------------------------------------------------------------
# 2. Item-KNN
# ---------------------------------------------------------------------------


class ItemKNNRecommender(BaseRecommender):
    """Filtrado colaborativo basado en ítems con similitud coseno dispersa.

    Similitud
        Coseno ajustado: coseno entre las columnas de residuos `r_ui - b_ui`
        (calificación menos la línea base de sesgos). Quitar los sesgos evita
        que dos películas parezcan similares solo porque ambas son populares o
        porque las califican usuarios generosos. Opcionalmente se aplica
        *shrinkage* `s_ij · n_ij / (n_ij + shrinkage)`, que castiga similitudes
        estimadas con pocos usuarios en común.

    Vecindario
        De cada película se guardan sus `k` vecinos con similitud positiva más
        alta (`k_max` al ajustar; `with_k()` recorta sin recalcular).

    Predicción de calificación
        `r̂_ui = b_ui + Σ_j s_ij (r_uj − b_uj) / Σ_j |s_ij|` sobre los vecinos `j`
        de `i` que el usuario calificó. Sin vecinos calificados → `b_ui`.

    Ranking top-N
        `score_ui = Σ_j s_ij · 1[r_uj ≥ 4]`: películas parecidas a muchas que el
        usuario disfrutó (señal implícita positiva del equipo). Se suma un
        desempate ínfimo por popularidad para usuarios sin positivos.
    """

    supports_rating_prediction = True

    def __init__(
        self,
        k: int = 50,
        k_max: int | None = None,
        shrinkage: float = 0.0,
        block_size: int = 512,
        n_jobs: int = 4,
        reg_user: float = 15.0,
        reg_item: float = 10.0,
        batch_size: int = 1024,
        verbose: bool = True,
    ) -> None:
        super().__init__(batch_size=batch_size)
        self.k = int(k)
        self.k_max = int(k_max) if k_max is not None else int(k)
        if self.k > self.k_max:
            raise ValueError("k no puede superar k_max.")
        self.shrinkage = float(shrinkage)
        self.block_size = int(block_size)
        self.n_jobs = int(n_jobs)
        self.reg_user = reg_user
        self.reg_item = reg_item
        self.verbose = verbose
        self.name = f"Item-KNN (k={self.k})"

    # -- ajuste -------------------------------------------------------------

    def fit(self, train_df: pd.DataFrame, movies_df: pd.DataFrame | None = None) -> "ItemKNNRecommender":
        inicio = time.time()
        R = self._fit_index(train_df)
        self.baseline_ = _BiasBaseline(self.reg_user, self.reg_item).fit(R)
        self.res_ = self.baseline_.residual_matrix(R)  # usuarios × ítems, residuos

        # Columnas de residuos normalizadas a norma 1 → el producto es el coseno.
        X = self.res_.tocsc()
        normas = np.sqrt(np.asarray(X.multiply(X).sum(axis=0)).ravel())
        normas[normas == 0] = 1.0
        Xn = (X @ csr_matrix((1.0 / normas, (np.arange(len(normas)), np.arange(len(normas)))),
                             shape=(len(normas),) * 2, dtype=np.float32)).tocsc().astype(np.float32)
        XnT = Xn.T.tocsr()  # ítems × usuarios
        Xn = Xn.tocsr()
        if self.shrinkage > 0:
            B = R.copy()
            B.data[:] = 1.0
            BT = B.T.tocsr()
        n_items = R.shape[1]
        kk = min(self.k_max, n_items - 1)
        vecinos = np.zeros((n_items, kk), dtype=np.int32)
        sims = np.zeros((n_items, kk), dtype=np.float32)

        def procesar(bloque: slice) -> None:
            S = (XnT[bloque] @ Xn).toarray()
            if self.shrinkage > 0:
                co = (BT[bloque] @ B).toarray()
                S *= co / (co + self.shrinkage)
            filas = np.arange(S.shape[0])
            S[filas, filas + bloque.start] = -np.inf  # sin auto-similitud
            idx, val = _top_k_rows(S, kk)
            vecinos[bloque] = idx
            sims[bloque] = val

        bloques = list(_batches(n_items, self.block_size))
        with ThreadPoolExecutor(max_workers=max(1, self.n_jobs)) as pool:
            list(pool.map(procesar, bloques))

        sims[~np.isfinite(sims)] = 0.0
        sims[sims < 0] = 0.0  # solo vecinos con similitud positiva
        self.neighbors_ = vecinos
        self.neighbor_sims_ = sims
        self.pos_ = R.copy()
        self.pos_.data = (self.pos_.data >= POSITIVE_THRESHOLD).astype(np.float32)
        self.pos_.eliminate_zeros()
        self._pop_tiebreak = (self.fallback_pop_ / (self.fallback_pop_.max() + 1.0) * 1e-6).astype(np.float32)
        self._build_neighborhood()
        self.is_fitted = True
        self.fit_seconds_ = time.time() - inicio
        if self.verbose:
            print(f"[{self.name}] similitud de {n_items:,} películas en {self.fit_seconds_:.1f} s")
        return self

    def _build_neighborhood(self) -> None:
        """Construye la matriz dispersa `S_k` (ítems × ítems) con los `k` vecinos."""
        n_items = self.neighbors_.shape[0]
        k = min(self.k, self.neighbors_.shape[1])
        filas = np.repeat(np.arange(n_items), k)
        S = csr_matrix(
            (self.neighbor_sims_[:, :k].ravel(), (filas, self.neighbors_[:, :k].ravel())),
            shape=(n_items, n_items),
            dtype=np.float32,
        )
        S.eliminate_zeros()
        self.S_T_ = S.T.tocsr()  # vecino j × objetivo i: score = fila_usuario @ S_T
        self.S_abs_T_ = abs(self.S_T_)

    def with_k(self, k: int) -> "ItemKNNRecommender":
        """Copia del modelo con un vecindario más pequeño, sin recalcular similitudes."""
        self._check_fitted()
        if k > self.neighbors_.shape[1]:
            raise ValueError(f"k={k} supera k_max={self.neighbors_.shape[1]} calculado en fit().")
        nuevo = copy.copy(self)
        nuevo.k = int(k)
        nuevo.name = f"Item-KNN (k={k})"
        nuevo._build_neighborhood()
        return nuevo

    # -- predicción ----------------------------------------------------------

    def _score_batch(self, user_idx, context=None, user_ids=None) -> np.ndarray:
        scores = (self.pos_[user_idx] @ self.S_T_).toarray()
        scores += self._pop_tiebreak
        return scores.astype(np.float32, copy=False)

    def predict_ratings(self, pairs_df: pd.DataFrame) -> np.ndarray:
        """Predice calificaciones acotadas a [0.5, 5.0]; fallback = línea base."""
        self._check_fitted()
        u, i = self._pair_indices(pairs_df)
        pred = self.baseline_.predict(u, i)
        calientes = np.flatnonzero((u >= 0) & (i >= 0))
        if calientes.size:
            uu, ii = u[calientes], i[calientes]
            orden = np.argsort(uu, kind="stable")
            uu, ii, calientes = uu[orden], ii[orden], calientes[orden]
            usuarios_unicos, inicio_u = np.unique(uu, return_index=True)
            limites = np.append(inicio_u, len(uu))
            for corte in _batches(len(usuarios_unicos), self.batch_size):
                lote = usuarios_unicos[corte]
                num = (self.res_[lote] @ self.S_T_).toarray()
                mascara = self.res_[lote].copy()
                mascara.data[:] = 1.0
                den = (mascara @ self.S_abs_T_).toarray()
                a, b = limites[corte.start], limites[corte.stop]
                fila_local = np.repeat(np.arange(len(lote)), np.diff(limites[corte.start:corte.stop + 1]))
                n = num[fila_local, ii[a:b]]
                d = den[fila_local, ii[a:b]]
                ajuste = np.divide(n, d, out=np.zeros_like(n), where=d > 1e-8)
                pred[calientes[a:b]] += ajuste
        return np.clip(pred, RATING_MIN, RATING_MAX).astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Factorización de matrices
# ---------------------------------------------------------------------------


class MatrixFactorizationRecommender(BaseRecommender):
    """Línea base de sesgos + SVD truncado de los residuos.

    `r̂_ui = mu + b_u + b_i + p_u · q_i`, donde `P·Qᵀ` es la aproximación de
    rango `n_factors` de la matriz dispersa de residuos `r_ui − b_ui`. Las
    celdas no observadas valen 0 en esa matriz, lo que equivale a suponer que,
    sin evidencia, la calificación coincide con la línea base (encoge las
    predicciones hacia los sesgos en vez de inventar gustos).

    El SVD (`TruncatedSVD`, algoritmo aleatorizado, semilla 42) se ajusta una
    vez con `n_factors_max`; `with_factors(f)` usa los `f` primeros factores,
    que son los de mayor valor singular.
    """

    supports_rating_prediction = True

    def __init__(
        self,
        n_factors: int = 50,
        n_factors_max: int | None = None,
        n_iter: int = 7,
        reg_user: float = 15.0,
        reg_item: float = 10.0,
        random_state: int = RANDOM_SEED,
        batch_size: int = 1024,
        verbose: bool = True,
    ) -> None:
        super().__init__(batch_size=batch_size)
        self.n_factors = int(n_factors)
        self.n_factors_max = int(n_factors_max) if n_factors_max is not None else int(n_factors)
        if self.n_factors > self.n_factors_max:
            raise ValueError("n_factors no puede superar n_factors_max.")
        self.n_iter = int(n_iter)
        self.reg_user = reg_user
        self.reg_item = reg_item
        self.random_state = int(random_state)
        self.verbose = verbose
        self.name = f"Factorización SVD (f={self.n_factors})"

    def fit(self, train_df: pd.DataFrame, movies_df: pd.DataFrame | None = None) -> "MatrixFactorizationRecommender":
        inicio = time.time()
        R = self._fit_index(train_df)
        self.baseline_ = _BiasBaseline(self.reg_user, self.reg_item).fit(R)
        residuos = self.baseline_.residual_matrix(R)
        svd = TruncatedSVD(
            n_components=self.n_factors_max,
            algorithm="randomized",
            n_iter=self.n_iter,
            random_state=self.random_state,
        )
        self.user_factors_full_ = svd.fit_transform(residuos).astype(np.float32)  # U·Σ
        self.item_factors_full_ = svd.components_.T.astype(np.float32)  # V
        self.singular_values_ = svd.singular_values_.astype(np.float32)
        self.explained_variance_ratio_ = svd.explained_variance_ratio_.astype(np.float32)
        self._set_factors(self.n_factors)
        self.is_fitted = True
        self.fit_seconds_ = time.time() - inicio
        if self.verbose:
            print(f"[{self.name}] SVD con {self.n_factors_max} factores en {self.fit_seconds_:.1f} s")
        return self

    def _set_factors(self, f: int) -> None:
        self.P_ = np.ascontiguousarray(self.user_factors_full_[:, :f])
        self.Q_ = np.ascontiguousarray(self.item_factors_full_[:, :f])

    def with_factors(self, n_factors: int) -> "MatrixFactorizationRecommender":
        """Copia del modelo con menos factores latentes, sin reajustar el SVD."""
        self._check_fitted()
        if n_factors > self.n_factors_max:
            raise ValueError(f"n_factors={n_factors} supera n_factors_max={self.n_factors_max}.")
        nuevo = copy.copy(self)
        nuevo.n_factors = int(n_factors)
        nuevo.name = f"Factorización SVD (f={n_factors})"
        nuevo._set_factors(int(n_factors))
        return nuevo

    def _score_batch(self, user_idx, context=None, user_ids=None) -> np.ndarray:
        # El término mu + b_u es constante por usuario: no cambia el orden pero
        # deja el puntaje en escala de estrellas.
        scores = self.P_[user_idx] @ self.Q_.T
        scores += self.baseline_.bi
        scores += (self.baseline_.mu + self.baseline_.bu[user_idx])[:, None]
        return scores.astype(np.float32, copy=False)

    def predict_ratings(self, pairs_df: pd.DataFrame) -> np.ndarray:
        """Predice calificaciones acotadas a [0.5, 5.0]; fallback = línea base."""
        self._check_fitted()
        u, i = self._pair_indices(pairs_df)
        pred = self.baseline_.predict(u, i)
        calientes = (u >= 0) & (i >= 0)
        if calientes.any():
            pred[calientes] += np.einsum("ij,ij->i", self.P_[u[calientes]], self.Q_[i[calientes]])
        return np.clip(pred, RATING_MIN, RATING_MAX).astype(np.float32)


# ---------------------------------------------------------------------------
# 4. Híbrido
# ---------------------------------------------------------------------------


class HybridRecommender(BaseRecommender):
    """Combinación ponderada de Item-KNN y factorización (y opcionalmente popularidad).

    Para cada usuario se toman como candidatos la unión del top-`candidate_pool`
    de cada modelo base (sin películas vistas). Dentro de esos candidatos cada
    puntaje se normaliza min-max **por usuario** a [0, 1] — las escalas no son
    comparables: Item-KNN suma similitudes y la factorización predice
    estrellas — y luego se mezclan:

        score = w_knn · knn_norm + w_mf · mf_norm (+ w_pop · pop_norm)

    con pesos que suman 1. Si los modelos base no están ajustados, `fit()` los
    ajusta con el mismo `train_df`.
    """

    supports_rating_prediction = False

    def __init__(
        self,
        knn: ItemKNNRecommender,
        mf: MatrixFactorizationRecommender,
        w_knn: float = 0.5,
        w_mf: float = 0.5,
        popularity: PopularityRecommender | None = None,
        w_pop: float = 0.0,
        candidate_pool: int = 200,
        batch_size: int = 1024,
    ) -> None:
        super().__init__(batch_size=batch_size)
        total = w_knn + w_mf + w_pop
        if not np.isclose(total, 1.0):
            raise ValueError(f"Los pesos deben sumar 1.0 (suman {total:.3f}).")
        if w_pop > 0 and popularity is None:
            raise ValueError("w_pop > 0 requiere un PopularityRecommender.")
        self.knn = knn
        self.mf = mf
        self.popularity = popularity
        self.w_knn = float(w_knn)
        self.w_mf = float(w_mf)
        self.w_pop = float(w_pop)
        self.candidate_pool = int(candidate_pool)
        sufijo = f", w_pop={w_pop:.2f}" if w_pop > 0 else ""
        self.name = f"Híbrido (w_knn={w_knn:.2f}, w_mf={w_mf:.2f}{sufijo})"

    def fit(self, train_df: pd.DataFrame, movies_df: pd.DataFrame | None = None) -> "HybridRecommender":
        for modelo in (self.knn, self.mf, self.popularity):
            if modelo is not None and not modelo.is_fitted:
                modelo.fit(train_df, movies_df)
        # Los tres modelos deben compartir el mismo espacio de ids.
        for modelo in (self.mf, self.popularity):
            if modelo is not None and not np.array_equal(modelo.item_ids_, self.knn.item_ids_):
                raise ValueError("Los modelos base deben ajustarse con el mismo train_df.")
        self.user_ids_ = self.knn.user_ids_
        self.item_ids_ = self.knn.item_ids_
        self.user_to_idx_ = self.knn.user_to_idx_
        self.item_to_idx_ = self.knn.item_to_idx_
        self.R_ = self.knn.R_
        self.fallback_pop_ = self.knn.fallback_pop_
        self.is_fitted = True
        return self

    def with_weights(self, w_knn: float, w_mf: float, w_pop: float = 0.0) -> "HybridRecommender":
        """Copia con otros pesos (reutiliza los modelos base ya ajustados)."""
        nuevo = HybridRecommender(
            self.knn, self.mf, w_knn, w_mf, self.popularity, w_pop, self.candidate_pool, self.batch_size
        )
        return nuevo.fit(pd.DataFrame(columns=["userId", "movieId", "rating"])) if self.is_fitted else nuevo

    def _score_batch(self, user_idx, context=None, user_ids=None) -> np.ndarray:
        componentes = [(self.w_knn, self.knn), (self.w_mf, self.mf), (self.w_pop, self.popularity)]
        crudos = []
        candidatos = np.zeros((len(user_idx), len(self.item_ids_)), dtype=bool)
        for peso, modelo in componentes:
            if modelo is None:
                continue
            s = modelo._score_batch(user_idx)
            self._mask_seen(s, user_idx)
            crudos.append((peso, s))
            # Candidatos: top-pool de cada modelo con peso > 0.
            if peso > 0:
                top, _ = _top_k_rows(s, self.candidate_pool)
                np.put_along_axis(candidatos, top, True, axis=1)
        candidatos &= np.isfinite(crudos[0][1])
        mezcla = np.zeros(candidatos.shape, dtype=np.float32)
        for peso, s in crudos:
            if peso > 0:
                mezcla += peso * _minmax_rows(s, candidatos)
        mezcla[~candidatos] = -np.inf
        return mezcla


# ---------------------------------------------------------------------------
# 5. Re-ranking con popularidad y contexto
# ---------------------------------------------------------------------------


class ContextualReranker(BaseRecommender):
    """Re-ranking del *pool* del híbrido con popularidad y afinidad contextual.

        score = alpha · model_norm + beta · pop_norm + gamma · context_norm

    con `alpha + beta + gamma = 1` y cada término normalizado min-max por
    usuario dentro de su *pool* de `candidate_pool` candidatos.

    - `model_norm`: puntaje del modelo base (híbrido).
    - `pop_norm`: `log(1 + popularidad)` del `PopularityRecommender` ajustado
      en `train` (el logaritmo evita que unos pocos éxitos aplasten la escala).
    - `context_norm`: afinidad del usuario por los géneros de la película en su
      `franja_horaria`. Para cada usuario y franja se cuenta en `train` cuántas
      calificaciones positivas (`rating >= 4`) dio a cada género y se suaviza
      con la distribución global de esa franja (*fallback*):

          aff(u, f, g) = (n_pos(u, f, g) + m · P_global(g | f)) / (n_pos(u, f) + m)

      La afinidad de una película es el promedio de `aff` sobre sus géneros.
      Con `m = smoothing` un usuario con poca actividad en esa franja se
      parece a la media de la franja, y uno muy activo a sí mismo.

    El contexto de cada usuario (`franja_horaria` de la petición) llega en el
    argumento `context` de `recommend()`; si falta, se usa su franja más
    frecuente en `train` y, en último caso, la franja más frecuente global.
    """

    supports_rating_prediction = False

    def __init__(
        self,
        base_model: BaseRecommender,
        popularity: PopularityRecommender,
        alpha: float = 0.7,
        beta: float = 0.15,
        gamma: float = 0.15,
        candidate_pool: int = 100,
        smoothing: float = 10.0,
        batch_size: int = 1024,
    ) -> None:
        super().__init__(batch_size=batch_size)
        total = alpha + beta + gamma
        if not np.isclose(total, 1.0):
            raise ValueError(f"alpha + beta + gamma debe ser 1.0 (suma {total:.3f}).")
        self.base_model = base_model
        self.popularity = popularity
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.candidate_pool = int(candidate_pool)
        self.smoothing = float(smoothing)
        self.name = f"Re-ranking contextual (α={alpha:.2f}, β={beta:.2f}, γ={gamma:.2f})"

    def fit(self, train_df: pd.DataFrame, movies_df: pd.DataFrame | None = None) -> "ContextualReranker":
        if movies_df is None:
            raise ValueError("ContextualReranker necesita movies_df para conocer los géneros.")
        if "franja_horaria" not in train_df.columns:
            raise KeyError("train_df debe incluir 'franja_horaria'.")
        for modelo in (self.base_model, self.popularity):
            if not modelo.is_fitted:
                modelo.fit(train_df, movies_df)
        self.user_ids_ = self.base_model.user_ids_
        self.item_ids_ = self.base_model.item_ids_
        self.user_to_idx_ = self.base_model.user_to_idx_
        self.item_to_idx_ = self.base_model.item_to_idx_
        self.R_ = self.base_model.R_
        self.fallback_pop_ = self.base_model.fallback_pop_

        # Popularidad alineada al espacio de ítems del modelo base.
        pop = pd.Series(self.popularity.item_scores_, index=self.popularity.item_ids_)
        pop = pop.reindex(self.item_ids_).fillna(0.0).to_numpy(dtype=np.float64)
        if self.popularity.method in {"count", "recent"}:
            pop = np.log1p(pop)
        self.pop_scores_ = pop.astype(np.float32)

        # Matriz ítem × género con filas que suman 1 (promedio sobre géneros).
        catalogo = movies_df.set_index("movieId")["genres"].reindex(self.item_ids_).fillna("(no genres listed)")
        listas = catalogo.astype(str).str.split("|")
        self.genres_ = sorted({g for lista in listas for g in lista})
        g_idx = {g: j for j, g in enumerate(self.genres_)}
        filas = np.repeat(np.arange(len(listas)), listas.str.len().to_numpy())
        columnas = np.array([g_idx[g] for lista in listas for g in lista])
        pesos = np.repeat(1.0 / listas.str.len().to_numpy(), listas.str.len().to_numpy())
        self.item_genre_ = csr_matrix(
            (pesos.astype(np.float32), (filas, columnas)), shape=(len(self.item_ids_), len(self.genres_))
        )

        # Conteo de positivos por usuario, franja y género (solo train).
        positivos = train_df.loc[train_df["rating"] >= POSITIVE_THRESHOLD, ["userId", "movieId", "franja_horaria"]]
        u = positivos["userId"].map(self.user_to_idx_).to_numpy()
        i = positivos["movieId"].map(self.item_to_idx_).to_numpy()
        f = positivos["franja_horaria"].map({fr: j for j, fr in enumerate(FRANJAS_HORARIAS)}).to_numpy()
        n_users, n_g = len(self.user_ids_), len(self.genres_)
        self.affinity_ = np.zeros((len(FRANJAS_HORARIAS), n_users, n_g), dtype=np.float32)
        self.global_affinity_ = np.zeros((len(FRANJAS_HORARIAS), n_g), dtype=np.float32)
        for j in range(len(FRANJAS_HORARIAS)):
            sel = f == j
            Uf = csr_matrix(
                (np.ones(sel.sum(), dtype=np.float32), (u[sel], i[sel])), shape=(n_users, len(self.item_ids_))
            )
            conteo = np.asarray((Uf @ self.item_genre_).todense(), dtype=np.float32)  # usuarios × géneros
            total_g = conteo.sum(axis=0)
            prior = total_g / max(total_g.sum(), 1.0)
            n_u = conteo.sum(axis=1, keepdims=True)
            self.affinity_[j] = (conteo + self.smoothing * prior) / (n_u + self.smoothing)
            self.global_affinity_[j] = prior

        # Franja por defecto: la más frecuente del usuario en train (y global).
        modal = build_user_context(train_df)
        self.default_franja_ = np.array(
            [FRANJAS_HORARIAS.index(modal.get(int(uid), "noche")) for uid in self.user_ids_], dtype=np.int8
        )
        self.global_franja_ = train_df["franja_horaria"].mode().iat[0]
        self.is_fitted = True
        return self

    def with_weights(self, alpha: float, beta: float, gamma: float) -> "ContextualReranker":
        """Copia con otros pesos (comparte los datos ajustados)."""
        nuevo = copy.copy(self)
        ContextualReranker.__init__(
            nuevo, self.base_model, self.popularity, alpha, beta, gamma,
            self.candidate_pool, self.smoothing, self.batch_size,
        )
        for atributo, valor in vars(self).items():
            if atributo.endswith("_") and not atributo.startswith("__"):
                setattr(nuevo, atributo, valor)
        nuevo.is_fitted = self.is_fitted
        return nuevo

    # -- pool y re-ranking (públicos para reutilizar el pool al ajustar pesos) --

    def candidate_pools(
        self, user_ids: Sequence[int], context: dict[int, str] | None = None
    ) -> dict[str, np.ndarray]:
        """Calcula una sola vez el pool del modelo base y los tres términos normalizados.

        Devuelve arreglos `(n_users, candidate_pool)`: `items` (índices
        internos), `model`, `pop` y `context` ya normalizados a [0, 1], y `valid`
        (máscara de candidatos existentes). Solo incluye usuarios con historial.
        """
        self._check_fitted()
        usuarios = np.asarray(pd.unique(np.asarray(user_ids, dtype=np.int64)))
        usuarios = usuarios[[int(u) in self.user_to_idx_ for u in usuarios]]
        idx = np.array([self.user_to_idx_[int(u)] for u in usuarios], dtype=np.int64)
        P = self.candidate_pool
        items = np.zeros((len(idx), P), dtype=np.int64)
        model = np.full((len(idx), P), -np.inf, dtype=np.float32)
        for corte in _batches(len(idx), self.batch_size):
            s = self.base_model._score_batch(idx[corte], context=context)
            self._mask_seen(s, idx[corte])
            top, val = _top_k_rows(s, P)
            items[corte], model[corte] = top, val
        valid = np.isfinite(model)
        franjas = self._franjas(usuarios, idx, context)
        afinidad = self.affinity_[franjas, idx]  # usuarios × géneros
        # context_ui = Σ_g G[i, g] · aff[u, g] solo para los ítems del pool.
        G = self.item_genre_
        ctx = np.zeros_like(model)
        for corte in _batches(len(idx), self.batch_size):
            Gi = G[items[corte].ravel()].toarray().reshape(items[corte].shape + (G.shape[1],))
            ctx[corte] = np.einsum("upg,ug->up", Gi, afinidad[corte])
        return {
            "userId": usuarios,
            "items": items,
            "valid": valid,
            "model": _minmax_rows(np.where(valid, model, 0.0), valid),
            "pop": _minmax_rows(self.pop_scores_[items], valid),
            "context": _minmax_rows(ctx, valid),
        }

    def rerank(self, pools: dict[str, np.ndarray], k: int = TOP_K) -> pd.DataFrame:
        """Aplica `alpha`, `beta` y `gamma` a un pool ya calculado y devuelve el top-k."""
        score = self.alpha * pools["model"] + self.beta * pools["pop"] + self.gamma * pools["context"]
        score = np.where(pools["valid"], score, -np.inf).astype(np.float32)
        orden, valores = _top_k_rows(score, k)
        items = np.take_along_axis(pools["items"], orden, axis=1)
        return _recs_frame(pools["userId"], self.item_ids_[items], valores)

    def recommend(
        self,
        user_ids: Sequence[int],
        k: int = TOP_K,
        exclude_seen: bool = True,
        context: dict[int, str] | None = None,
    ) -> pd.DataFrame:
        """Retorna columnas exactas: ['userId', 'movieId', 'score', 'rank'] (rank de 1 a k)."""
        self._check_fitted()
        usuarios = np.asarray(pd.unique(np.asarray(user_ids, dtype=np.int64)))
        conocidos = np.array([int(u) in self.user_to_idx_ for u in usuarios], dtype=bool)
        partes = []
        if conocidos.any():
            partes.append(self.rerank(self.candidate_pools(usuarios[conocidos], context), k))
        if (~conocidos).any():
            partes.append(self.popularity._popularity_fallback(usuarios[~conocidos], k))
        recs = pd.concat(partes, ignore_index=True) if partes else _empty_recs()
        orden = pd.Series(np.arange(len(usuarios)), index=usuarios)
        recs = recs.assign(_o=recs["userId"].map(orden)).sort_values(["_o", "rank"], kind="stable")
        return recs.drop(columns="_o").reset_index(drop=True)

    def _franjas(self, usuarios: np.ndarray, idx: np.ndarray, context: dict[int, str] | None) -> np.ndarray:
        franjas = self.default_franja_[idx].astype(np.int64)
        if context:
            mapa = {fr: j for j, fr in enumerate(FRANJAS_HORARIAS)}
            for pos, uid in enumerate(usuarios):
                fr = context.get(int(uid))
                if fr in mapa:
                    franjas[pos] = mapa[fr]
        return franjas

    def _score_batch(self, user_idx, context=None, user_ids=None) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError("ContextualReranker puntúa sobre el pool; usa recommend().")


# ---------------------------------------------------------------------------
# Construcción desde best_params.json (para 03_caso_netflix.ipynb)
# ---------------------------------------------------------------------------


def build_models_from_params(
    params: dict[str, Any],
    train_df: pd.DataFrame,
    movies_df: pd.DataFrame,
    verbose: bool = True,
) -> dict[str, BaseRecommender]:
    """Ajusta los 5 modelos con los hiperparámetros de `outputs/tables/best_params.json`.

    Pensado para la integración final (I2): recibe `train` completo y devuelve
    un diccionario `{'popularidad', 'item_knn', 'factorizacion', 'hibrido',
    'reranking'}` con todos los modelos ajustados y listos para `recommend()`.
    """
    p_pop = params["popularity"]
    p_knn = params["item_knn"]
    p_mf = params["matrix_factorization"]
    p_hyb = params["hybrid"]
    p_rr = params["reranker"]

    pop = PopularityRecommender(
        method=p_pop["method"], window_days=p_pop.get("window_days"), min_votes=p_pop.get("min_votes", 100)
    ).fit(train_df)
    knn = ItemKNNRecommender(
        k=p_knn["k"], shrinkage=p_knn.get("shrinkage", 0.0), verbose=verbose
    ).fit(train_df)
    mf = MatrixFactorizationRecommender(n_factors=p_mf["n_factors"], verbose=verbose).fit(train_df)
    hibrido = HybridRecommender(
        knn, mf, w_knn=p_hyb["w_knn"], w_mf=p_hyb["w_mf"], candidate_pool=p_hyb["candidate_pool"]
    ).fit(train_df)
    reranker = ContextualReranker(
        hibrido,
        pop,
        alpha=p_rr["alpha"],
        beta=p_rr["beta"],
        gamma=p_rr["gamma"],
        candidate_pool=p_rr["candidate_pool"],
        smoothing=p_rr.get("smoothing", 10.0),
    ).fit(train_df, movies_df)
    return {
        "popularidad": pop,
        "item_knn": knn,
        "factorizacion": mf,
        "hibrido": hibrido,
        "reranking": reranker,
    }
