"""Armado y validación de la página de inicio personalizada (Parte E — Caso Netflix).

Este módulo implementa la selección reproducible de 3 perfiles de usuario (actividad alta,
moderada y baja en ``train``), la generación de 3 a 4 filas de recomendaciones de 10 películas
con prioridad configurable (``row_order``) y garantía estricta de cero repeticiones, cero
ítems ya vistos y cero fuga temporal (solo películas presentes en ``train``), respetando el
contrato de la sección 4.5 de la guía.
"""

from __future__ import annotations

from collections.abc import Iterable
import re
from typing import Any

import numpy as np
import pandas as pd

RANDOM_SEED: int = 42
POSITIVE_THRESHOLD: float = 4.0

DEFAULT_ROW_ORDER: list[str] = [
    "Mejores selecciones",
    "Populares",
    "Su género favorito",
    "Novedades",
]

PROFILE_ROW_ORDERS: dict[str, list[str]] = {
    "alto": [
        "Mejores selecciones",
        "Su género favorito",
        "Novedades",
        "Populares",
    ],
    "moderado": [
        "Mejores selecciones",
        "Populares",
        "Su género favorito",
        "Novedades",
    ],
    "bajo": [
        "Populares",
        "Novedades",
        "Mejores selecciones",
        "Su género favorito",
    ],
}

_ROW_ALIASES: dict[str, str] = {
    "mejores selecciones": "mejores_selecciones",
    "mejores_selecciones": "mejores_selecciones",
    "top_picks": "mejores_selecciones",
    "populares": "populares",
    "popular": "populares",
    "su género favorito": "genero_favorito",
    "su genero favorito": "genero_favorito",
    "género favorito": "genero_favorito",
    "genero favorito": "genero_favorito",
    "genero_favorito": "genero_favorito",
    "novedades": "novedades",
    "estrenos": "novedades",
}


def default_row_order_for_profile(profile: str) -> list[str]:
    """Devuelve el orden recomendado de filas según el perfil de actividad del usuario."""
    key = profile.strip().lower()
    if key not in PROFILE_ROW_ORDERS:
        raise ValueError(f"Perfil no reconocido: {profile!r}. Use 'alto', 'moderado' o 'bajo'.")
    return list(PROFILE_ROW_ORDERS[key])


def _normalize_row_type(row_name: str) -> str:
    """Convierte el nombre visible o clave de una fila en su identificador canónico."""
    cleaned = row_name.strip().lower()
    if cleaned.startswith("su género favorito") or cleaned.startswith("su genero favorito"):
        return "genero_favorito"
    if cleaned in _ROW_ALIASES:
        return _ROW_ALIASES[cleaned]
    raise ValueError(
        f"Tipo de fila no soportado: {row_name!r}. "
        "Use 'Mejores selecciones', 'Populares', 'Su género favorito' o 'Novedades'."
    )


def _extract_year_fallback(titles: pd.Series) -> pd.Series:
    """Extrae el año de estreno entre paréntesis del título si la columna 'anio' no existe."""
    years = titles.astype(str).str.extract(r"\((\d{4})\)\s*$", expand=False)
    return pd.to_numeric(years, errors="coerce").astype("Int16")


def _prepare_movies_index(movies_df: pd.DataFrame) -> pd.DataFrame:
    """Valida columnas mínimas del catálogo y prepara una copia compacta indexada por movieId."""
    required = {"movieId", "title", "genres"}
    missing = required.difference(movies_df.columns)
    if missing:
        raise ValueError(f"movies_df no contiene las columnas requeridas: {sorted(missing)}.")

    cols = ["movieId", "title", "genres"] + (["anio"] if "anio" in movies_df.columns else [])
    catalog = movies_df[cols].drop_duplicates(subset=["movieId"], keep="first").copy()
    catalog["movieId"] = catalog["movieId"].astype("int32")
    if "anio" not in catalog.columns:
        catalog["anio"] = _extract_year_fallback(catalog["title"])
    else:
        catalog["anio"] = pd.to_numeric(catalog["anio"], errors="coerce").astype("Int16")

    return catalog[["movieId", "title", "genres", "anio"]].set_index("movieId")


def select_sample_users(train_df: pd.DataFrame, seed: int = RANDOM_SEED) -> dict[str, int]:
    """Devuelve ``{'alto': uid1, 'moderado': uid2, 'bajo': uid3}`` según actividad en ``train``.

    Criterios cuantitativos explícitos sobre el conteo de interacciones por usuario en ``train``:
    - ``alto``: usuarios en el decil superior de actividad (``>= percentil 90``).
    - ``moderado``: usuarios en la banda central alrededor de la mediana (``[P40, P60]``).
    - ``bajo``: usuarios en el cuartil inferior de actividad (``<= percentil 25``).

    Dentro de cada estrato se priorizan usuarios con al menos una calificación positiva
    (``rating >= 4.0``) para identificar su género favorito de forma fiable, y se muestrea
    de manera determinista con ``seed``.
    """
    if "userId" not in train_df.columns:
        raise ValueError("train_df debe contener la columna 'userId'.")

    counts = train_df.groupby("userId", sort=True).size()
    if len(counts) < 3:
        raise ValueError("train_df debe tener al menos 3 usuarios distintos para seleccionar perfiles.")

    if "rating" in train_df.columns:
        pos_mask = train_df["rating"].to_numpy() >= POSITIVE_THRESHOLD
        pos_users_arr = np.unique(train_df["userId"].to_numpy()[pos_mask])
    else:
        pos_users_arr = counts.index.to_numpy()

    q25 = float(counts.quantile(0.25))
    q40 = float(counts.quantile(0.40))
    q60 = float(counts.quantile(0.60))
    q90 = float(counts.quantile(0.90))

    strata: dict[str, np.ndarray] = {
        "alto": counts.index[counts >= q90].to_numpy(dtype=np.int64),
        "moderado": counts.index[(counts >= q40) & (counts <= q60)].to_numpy(dtype=np.int64),
        "bajo": counts.index[counts <= q25].to_numpy(dtype=np.int64),
    }

    rng = np.random.default_rng(seed)
    selected: dict[str, int] = {}
    used: set[int] = set()

    sorted_by_activity = counts.sort_values(ascending=False)
    fallback_candidates = {
        "alto": int(sorted_by_activity.index[0]),
        "moderado": int(sorted_by_activity.index[len(sorted_by_activity) // 2]),
        "bajo": int(sorted_by_activity.index[-1]),
    }

    for profile in ("alto", "moderado", "bajo"):
        pool_arr = strata[profile]
        if used:
            pool_arr = pool_arr[~np.isin(pool_arr, np.fromiter(used, dtype=np.int64))]
        pool_pos_arr = pool_arr[np.isin(pool_arr, pos_users_arr, assume_unique=False)]
        effective_pool = pool_pos_arr if pool_pos_arr.size > 0 else pool_arr

        if effective_pool.size > 0:
            chosen = int(rng.choice(effective_pool))
        else:
            cand = fallback_candidates[profile]
            if cand in used:
                remaining = [int(u) for u in sorted_by_activity.index if int(u) not in used]
                chosen = remaining[0]
            else:
                chosen = cand

        selected[profile] = chosen
        used.add(chosen)

    return selected


def describe_sample_users(
    train_df: pd.DataFrame,
    sample_users: dict[str, int],
    movies_df: pd.DataFrame | None = None,
    positive_threshold: float = POSITIVE_THRESHOLD,
) -> pd.DataFrame:
    """Resume cuantitativamente los 3 perfiles seleccionados y los umbrales de actividad."""
    counts = train_df.groupby("userId").size()
    q25 = float(counts.quantile(0.25))
    q40 = float(counts.quantile(0.40))
    q60 = float(counts.quantile(0.60))
    q90 = float(counts.quantile(0.90))

    criteria = {
        "alto": f"actividad >= P90 ({q90:.0f} ratings)",
        "moderado": f"P40 ({q40:.0f}) <= actividad <= P60 ({q60:.0f} ratings)",
        "bajo": f"actividad <= P25 ({q25:.0f} ratings)",
    }

    # Filtrar solo las filas de los 3 usuarios seleccionados (evita escanear train 3 veces)
    selected_ids = np.array(list(sample_users.values()), dtype=np.int64)
    sub_train = train_df.loc[np.isin(train_df["userId"].to_numpy(), selected_ids)]

    rows: list[dict[str, Any]] = []
    for profile, uid in sample_users.items():
        u_df = sub_train.loc[sub_train["userId"] == uid]
        n_ratings = int(len(u_df))
        percentile = float((counts <= n_ratings).mean() * 100.0)
        mean_rating = float(u_df["rating"].mean()) if "rating" in u_df.columns and n_ratings > 0 else float("nan")
        n_pos = int((u_df["rating"] >= positive_threshold).sum()) if "rating" in u_df.columns else 0
        franja_mod = (
            str(u_df["franja_horaria"].mode().iloc[0])
            if "franja_horaria" in u_df.columns and not u_df["franja_horaria"].dropna().empty
            else "noche"
        )
        fav_genre = (
            get_user_favorite_genre(uid, u_df, movies_df, positive_threshold=positive_threshold)
            if movies_df is not None
            else None
        )

        row: dict[str, Any] = {
            "perfil": profile,
            "userId": int(uid),
            "n_ratings_train": n_ratings,
            "n_positivos_train": n_pos,
            "rating_promedio": round(mean_rating, 3),
            "percentil_actividad": round(percentile, 1),
            "franja_frecuente": franja_mod,
            "criterio_umbral": criteria.get(profile, "personalizado"),
        }
        if fav_genre is not None:
            row["genero_favorito"] = fav_genre
        rows.append(row)

    return pd.DataFrame(rows)


def _top_genre_from_history(
    user_hist: pd.DataFrame,
    catalog: pd.DataFrame,
    positive_threshold: float = POSITIVE_THRESHOLD,
) -> str:
    """Determina el género favorito dado el historial ya filtrado del usuario y el catálogo indexado."""
    pos_hist = user_hist.loc[user_hist["rating"] >= positive_threshold]
    source = pos_hist if not pos_hist.empty else user_hist

    if not source.empty:
        merged = source.join(catalog[["genres"]], on="movieId", how="inner")
        if not merged.empty:
            exploded = (
                merged.assign(genre=merged["genres"].astype(str).str.split("|"))
                .explode("genre")
            )
            exploded["genre"] = exploded["genre"].str.strip()
            exploded = exploded[
                exploded["genre"].ne("")
                & exploded["genre"].ne("(no genres listed)")
                & exploded["genre"].notna()
            ]
            if not exploded.empty:
                stats = (
                    exploded.groupby("genre", as_index=False)
                    .agg(conteo=("rating", "size"), promedio=("rating", "mean"))
                    .sort_values(["conteo", "promedio", "genre"], ascending=[False, False, True])
                )
                return str(stats.iloc[0]["genre"])

    # Respaldo global del catálogo si el usuario solo calificó títulos sin género listado
    all_genres = catalog["genres"].astype(str).str.split("|").explode().str.strip()
    all_genres = all_genres[all_genres.ne("") & all_genres.ne("(no genres listed)")]
    if not all_genres.empty:
        return str(all_genres.value_counts().index[0])
    return "Drama"


def get_user_favorite_genre(
    user_id: int,
    train_df: pd.DataFrame,
    movies_df: pd.DataFrame,
    positive_threshold: float = POSITIVE_THRESHOLD,
) -> str:
    """Determina el género favorito del usuario a partir de su historial en ``train_df``.

    Prioriza las interacciones positivas (``rating >= positive_threshold``). Si el usuario no
    tiene calificaciones positivas, usa todo su historial en ``train_df``.
    """
    catalog = _prepare_movies_index(movies_df)
    user_hist = train_df.loc[train_df["userId"] == user_id, ["movieId", "rating"]]
    return _top_genre_from_history(user_hist, catalog, positive_threshold=positive_threshold)


def _movie_has_genre(genres_series: pd.Series, genre: str) -> pd.Series:
    """Verifica coincidencia exacta del token de género en cadenas separadas por '|'."""
    pattern = rf"(?:^|\|){re.escape(genre)}(?:\||$)"
    return genres_series.astype(str).str.contains(pattern, regex=True, na=False)


def _format_row_df(
    movie_ids: list[int],
    scores: list[float],
    catalog: pd.DataFrame,
    motivo: str,
) -> pd.DataFrame:
    """Ensambla el DataFrame estandarizado de una fila de la página de inicio."""
    records: list[dict[str, Any]] = []
    for rank_idx, (mid, sc) in enumerate(zip(movie_ids, scores), start=1):
        if mid in catalog.index:
            info = catalog.loc[mid]
            title = str(info["title"])
            genres = str(info["genres"])
            anio = info["anio"]
        else:
            title = f"Movie {mid}"
            genres = "(no genres listed)"
            anio = pd.NA

        records.append(
            {
                "rank": int(rank_idx),
                "movieId": int(mid),
                "title": title,
                "genres": genres,
                "anio": anio,
                "score": float(sc),
                "motivo": motivo,
            }
        )
    df = pd.DataFrame(
        records,
        columns=["rank", "movieId", "title", "genres", "anio", "score", "motivo"],
    )
    if not df.empty:
        df["rank"] = df["rank"].astype("int16")
        df["movieId"] = df["movieId"].astype("int32")
        df["anio"] = pd.to_numeric(df["anio"], errors="coerce").astype("Int16")
        df["score"] = df["score"].astype("float32")
    return df


def build_user_homepage(
    user_id: int,
    train_df: pd.DataFrame,
    movies_df: pd.DataFrame,
    recommender: object,
    pop_scores: pd.Series,
    franja_horaria: str,
    n_per_row: int = 10,
    row_order: list[str] | None = None,
    train_item_counts: pd.Series | None = None,
) -> dict[str, pd.DataFrame]:
    """Genera 3 o 4 filas de 10 películas sin repetir ``movieId`` ni incluir ítems ya vistos.

    Todas las filas se restringen estrictamente a películas presentes en ``train_df`` para
    evitar fuga temporal de estrenos posteriores a la fecha de corte. Las filas se llenan
    en el orden de prioridad ``row_order``: un título elegido en una fila superior se excluye
    automáticamente de las filas siguientes.

    Parámetros
    ----------
    user_id:
        Identificador del usuario en ``train_df``.
    train_df:
        Conjunto de entrenamiento (usado para historial visto, soporte en ``train`` y género favorito).
    movies_df:
        Catálogo de películas con columnas ``movieId``, ``title``, ``genres`` y ``anio``.
    recommender:
        Modelo con método ``recommend(user_ids, k, exclude_seen, context)``.
    pop_scores:
        Serie de popularidad indexada por ``movieId`` (mayor valor = más popular, calculada en ``train``).
    franja_horaria:
        Franja horaria de contexto (``madrugada``, ``manana``, ``tarde``, ``noche``).
    n_per_row:
        Cantidad de películas por fila (por defecto 10).
    row_order:
        Orden de prioridad de las filas. Por defecto usa
        ``['Mejores selecciones', 'Populares', 'Su género favorito', 'Novedades']``.
    train_item_counts:
        Serie opcional precalculada ``train_df.groupby('movieId').size()`` para evitar
        recalcular conteos en memoria cuando se arman múltiples páginas.
    """
    if n_per_row <= 0:
        raise ValueError("n_per_row debe ser un entero positivo.")

    catalog_full = _prepare_movies_index(movies_df)

    # Conteo de calificaciones en train para garantizar respaldo real y cero fuga temporal
    if train_item_counts is None:
        item_counts = train_df.groupby("movieId").size().astype("int32")
    else:
        item_counts = train_item_counts.astype("int32")

    # Restringir el catálogo utilizable a películas existentes en train (evita recomendar estrenos futuros)
    train_movie_index = catalog_full.index.intersection(item_counts.index)
    catalog = catalog_full.loc[train_movie_index]

    # Una sola lectura del historial del usuario en train_df
    user_hist = train_df.loc[train_df["userId"] == int(user_id), ["movieId", "rating"]]
    seen_movies: set[int] = set(np.unique(user_hist["movieId"].to_numpy()).tolist())
    used_movies: set[int] = set()

    # Normalizar pop_scores restringido a películas conocidas en train
    pop_clean = pop_scores.dropna().copy()
    pop_clean.index = pop_clean.index.astype(int)
    pop_clean = pop_clean[~pop_clean.index.duplicated(keep="first")]
    pop_clean = pop_clean.loc[pop_clean.index.isin(catalog.index)].sort_values(ascending=False)

    requested_rows = list(row_order) if row_order is not None else list(DEFAULT_ROW_ORDER)
    canonical_rows = [_normalize_row_type(r) for r in requested_rows]
    candidate_pool_size = max(n_per_row * max(len(canonical_rows), 4) * 3, 150)

    rec_candidates = recommender.recommend(  # type: ignore[attr-defined]
        user_ids=[int(user_id)],
        k=candidate_pool_size,
        exclude_seen=True,
        context={int(user_id): str(franja_horaria)},
    )
    if rec_candidates is not None and not rec_candidates.empty:
        rec_candidates = rec_candidates.loc[rec_candidates["userId"] == int(user_id)].copy()
        if "rank" in rec_candidates.columns:
            rec_candidates = rec_candidates.sort_values("rank", ascending=True)
        elif "score" in rec_candidates.columns:
            rec_candidates = rec_candidates.sort_values("score", ascending=False)
        rec_candidates = rec_candidates.drop_duplicates(subset=["movieId"], keep="first")
        rec_score_map: dict[int, float] = {
            int(mid): float(sc)
            for mid, sc in zip(rec_candidates["movieId"].to_numpy(), rec_candidates["score"].to_numpy())
        }
        rec_ordered_ids: list[int] = [int(mid) for mid in rec_candidates["movieId"].to_numpy()]
    else:
        rec_score_map = {}
        rec_ordered_ids = []

    fav_genre = _top_genre_from_history(user_hist, catalog_full)

    def _pick_from_pairs(pairs: Iterable[tuple[int, float]], limit: int) -> tuple[list[int], list[float]]:
        chosen_ids: list[int] = []
        chosen_scores: list[float] = []
        for mid, sc in pairs:
            if mid in seen_movies or mid in used_movies or mid not in catalog.index:
                continue
            chosen_ids.append(mid)
            chosen_scores.append(float(sc))
            used_movies.add(mid)
            if len(chosen_ids) >= limit:
                break
        return chosen_ids, chosen_scores

    homepage: dict[str, pd.DataFrame] = {}

    for row_type in canonical_rows:
        if row_type == "mejores_selecciones":
            primary_pairs = [(mid, rec_score_map[mid]) for mid in rec_ordered_ids]
            ids, scores = _pick_from_pairs(primary_pairs, n_per_row)
            if len(ids) < n_per_row:
                pad_pairs = [(int(mid), float(sc)) for mid, sc in pop_clean.items()]
                pad_ids, pad_scores = _pick_from_pairs(pad_pairs, n_per_row - len(ids))
                ids.extend(pad_ids)
                scores.extend(pad_scores)
            homepage["Mejores selecciones"] = _format_row_df(
                ids,
                scores,
                catalog,
                motivo=f"Recomendador principal (franja: {franja_horaria})",
            )

        elif row_type == "populares":
            pop_pairs = [(int(mid), float(sc)) for mid, sc in pop_clean.items()]
            ids, scores = _pick_from_pairs(pop_pairs, n_per_row)
            homepage["Populares"] = _format_row_df(
                ids,
                scores,
                catalog,
                motivo="Popularidad en train",
            )

        elif row_type == "genero_favorito":
            genre_mask = _movie_has_genre(catalog["genres"], fav_genre)
            genre_movie_ids = set(catalog.index[genre_mask].to_numpy().tolist())

            personalized_genre = [
                (mid, rec_score_map[mid]) for mid in rec_ordered_ids if mid in genre_movie_ids
            ]
            pop_genre = [
                (int(mid), float(sc)) for mid, sc in pop_clean.items() if int(mid) in genre_movie_ids
            ]
            remaining_genre = [
                (int(mid), 0.0)
                for mid in sorted(genre_movie_ids)
                if mid not in rec_score_map and mid not in pop_clean.index
            ]
            ids, scores = _pick_from_pairs(
                personalized_genre + pop_genre + remaining_genre,
                n_per_row,
            )
            homepage[f"Su género favorito ({fav_genre})"] = _format_row_df(
                ids,
                scores,
                catalog,
                motivo=f"Afinidad histórica en género {fav_genre}",
            )

        elif row_type == "novedades":
            nov_df = catalog.loc[catalog["anio"].notna()].copy()
            nov_df = nov_df.loc[~nov_df.index.isin(seen_movies | used_movies)]
            nov_df["n_votos_train"] = nov_df.index.map(item_counts).fillna(0).astype(np.int32)
            nov_df["pop_score"] = nov_df.index.map(pop_clean).fillna(0.0).astype(np.float32)

            # Exigir respaldo real de votos en train (evita estrenos con muy pocas valoraciones),
            # relajando progresivamente el umbral si el catálogo de prueba es pequeño.
            q50_votes = float(item_counts.quantile(0.50)) if not item_counts.empty else 0.0
            q25_votes = float(item_counts.quantile(0.25)) if not item_counts.empty else 0.0
            support_thresholds = [
                max(100.0, q50_votes),
                max(50.0, q25_votes),
                20.0,
                5.0,
                1.0,
            ]

            selected_nov = pd.DataFrame()
            for min_sup in support_thresholds:
                cand_nov = nov_df.loc[nov_df["n_votos_train"] >= min_sup]
                if len(cand_nov) >= n_per_row or min_sup == 1.0:
                    selected_nov = cand_nov.sort_values(
                        by=["anio", "pop_score", "n_votos_train"],
                        ascending=[False, False, False],
                    )
                    break

            nov_pairs = [
                (int(mid), float(sc))
                for mid, sc in zip(selected_nov.index.to_numpy(), selected_nov["pop_score"].to_numpy())
            ]
            ids, scores = _pick_from_pairs(nov_pairs, n_per_row)
            homepage["Novedades"] = _format_row_df(
                ids,
                scores,
                catalog,
                motivo="Estrenos más recientes en train con respaldo",
            )

    return homepage


def validate_no_duplicates(homepage: dict[str, pd.DataFrame]) -> bool:
    """Verifica que ningún ``movieId`` se repita dentro de una fila ni entre filas."""
    seen: set[int] = set()
    for row_name, df in homepage.items():
        if "movieId" not in df.columns:
            raise ValueError(f"La fila {row_name!r} no contiene la columna 'movieId'.")
        row_ids = df["movieId"].to_numpy().tolist()
        if len(row_ids) != len(set(row_ids)):
            return False
        if seen.intersection(row_ids):
            return False
        seen.update(row_ids)
    return True


def validate_homepage_constraints(
    homepage: dict[str, pd.DataFrame],
    seen_movie_ids: set[int] | None = None,
    expected_n_per_row: int | None = None,
    allowed_movie_ids: set[int] | None = None,
) -> bool:
    """Verifica integridad completa: sin duplicados, sin vistos, sin fuga temporal y tamaño por fila."""
    if not validate_no_duplicates(homepage):
        return False

    for df in homepage.values():
        if expected_n_per_row is not None and len(df) != expected_n_per_row:
            return False
        row_ids = set(df["movieId"].to_numpy().tolist())
        if seen_movie_ids is not None and seen_movie_ids.intersection(row_ids):
            return False
        if allowed_movie_ids is not None and not row_ids.issubset(allowed_movie_ids):
            return False

    return True


def homepage_to_dataframe(
    homepage: dict[str, pd.DataFrame],
    user_id: int,
    profile: str,
    franja_horaria: str,
) -> pd.DataFrame:
    """Aplana la página de inicio en una sola tabla exportable a CSV (``tab04_homepage_*.csv``)."""
    frames: list[pd.DataFrame] = []
    for row_order_idx, (row_name, df) in enumerate(homepage.items(), start=1):
        part = df.copy()
        part.insert(0, "fila", row_name)
        part.insert(0, "orden_fila", np.int8(row_order_idx))
        part.insert(0, "franja_horaria", franja_horaria)
        part.insert(0, "userId", np.int32(user_id))
        part.insert(0, "perfil", profile)
        frames.append(part)

    if not frames:
        return pd.DataFrame(
            columns=[
                "perfil",
                "userId",
                "franja_horaria",
                "orden_fila",
                "fila",
                "rank",
                "movieId",
                "title",
                "genres",
                "anio",
                "score",
                "motivo",
            ]
        )
    return pd.concat(frames, ignore_index=True)
