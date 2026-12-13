"""Métricas de evaluación offline para el prototipo de recomendación (Caso Netflix).

Este módulo implementa métricas de predicción de calificación (RMSE y MAE, tanto globales
como en pares «en caliente» usuario–película conocidos en ``train``) y métricas de ranking
top-K con ganancias binarias (Precision@K, Recall@K, NDCG@K, error estándar de NDCG@K y
cobertura de catálogo), respetando el contrato compartido del proyecto (sección 4.4 de la guía).

Decisiones de memoria para ``ml-32m``:
- Se utilizan arreglos NumPy compactos (`np.unique`, `np.isin`) en lugar de sets Python masivos.
- La evaluación de ``predict_ratings`` sobre millones de pares de ``test`` se ejecuta por lotes
  para no duplicar arreglos densos en RAM.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
import time
from typing import Any

import numpy as np
import pandas as pd

RANDOM_SEED: int = 42
POSITIVE_THRESHOLD: float = 4.0
TOP_K: int = 10


def _validate_rating_arrays(
    y_true: np.ndarray | Sequence[float],
    y_pred: np.ndarray | Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Convierte y valida vectores de calificaciones reales y predichas."""
    true_arr = np.asarray(y_true, dtype=np.float64).ravel()
    pred_arr = np.asarray(y_pred, dtype=np.float64).ravel()

    if true_arr.shape != pred_arr.shape:
        raise ValueError(
            f"Las longitudes no coinciden: y_true={true_arr.shape[0]}, y_pred={pred_arr.shape[0]}."
        )
    if true_arr.size == 0:
        return true_arr, pred_arr
    if not np.all(np.isfinite(true_arr)) or not np.all(np.isfinite(pred_arr)):
        raise ValueError("y_true y y_pred no pueden contener valores NaN ni infinitos.")
    return true_arr, pred_arr


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calcula la raíz del error cuadrático medio (RMSE)."""
    true_arr, pred_arr = _validate_rating_arrays(y_true, y_pred)
    if true_arr.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean((true_arr - pred_arr) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calcula el error absoluto medio (MAE)."""
    true_arr, pred_arr = _validate_rating_arrays(y_true, y_pred)
    if true_arr.size == 0:
        return float("nan")
    return float(np.mean(np.abs(true_arr - pred_arr)))


def get_evaluable_users(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    positive_threshold: float = POSITIVE_THRESHOLD,
    max_users: int | None = None,
    seed: int = RANDOM_SEED,
) -> list[int]:
    """Obtiene los usuarios evaluables para ranking top-K sin fuga de datos.

    Un usuario es evaluable si:
    1. Está presente en ``train_df`` (se excluyen usuarios en arranque en frío).
    2. Tiene al menos una interacción positiva (``rating >= positive_threshold``) en ``test_df``.

    Si ``max_users`` está definido y la cantidad de usuarios supera ese límite, selecciona
    una muestra fija reproducible con ``seed``.
    """
    if "userId" not in train_df.columns:
        raise ValueError("train_df debe contener la columna 'userId'.")
    required_test = {"userId", "rating"}
    missing_test = required_test.difference(test_df.columns)
    if missing_test:
        raise ValueError(f"test_df no contiene las columnas requeridas: {sorted(missing_test)}.")

    train_users = np.unique(train_df["userId"].to_numpy())
    pos_mask = test_df["rating"].to_numpy() >= positive_threshold
    pos_test_users = np.unique(test_df["userId"].to_numpy()[pos_mask])
    eligible = np.intersect1d(train_users, pos_test_users, assume_unique=True)

    if max_users is not None:
        if max_users <= 0:
            raise ValueError("max_users debe ser un entero positivo o None.")
        if eligible.size > max_users:
            rng = np.random.default_rng(seed)
            sampled = rng.choice(eligible, size=max_users, replace=False)
            eligible = np.sort(sampled)

    return [int(uid) for uid in eligible]


def evaluate_ranking(
    recs_df: pd.DataFrame,
    test_df: pd.DataFrame,
    k: int = TOP_K,
    positive_threshold: float = POSITIVE_THRESHOLD,
    catalog_size: int | None = None,
    eval_users: Sequence[int] | None = None,
) -> dict[str, float]:
    """Evalúa recomendaciones top-K con Precision@K, Recall@K, NDCG@K, error estándar y cobertura.

    Usa ganancias binarias (relevante si ``rating >= positive_threshold``) y la fórmula
    estándar de descuento logarítmico ``1 / log2(rank + 1)`` con ``rank`` en 1..K.

    Parámetros
    ----------
    recs_df:
        DataFrame con columnas ``['userId', 'movieId', 'score', 'rank']`` (al menos
        ``'userId'`` y ``'movieId'``, más ``'rank'`` o ``'score'`` para ordenar).
    test_df:
        DataFrame de evaluación con columnas ``['userId', 'movieId', 'rating']``.
    k:
        Corte superior del ranking (por defecto 10).
    positive_threshold:
        Umbral de calificación para definir una interacción positiva (por defecto 4.0).
    catalog_size:
        Número total de películas del catálogo (p. ej. ítems en ``train``) para calcular
        ``catalog_coverage``. Si es ``None``, se devuelve ``NaN``.
    eval_users:
        Lista opcional de usuarios objetivo a evaluar. Si se proporciona, todo usuario en
        ``eval_users`` con al menos un positivo en ``test_df`` entra en el promedio (recibiendo
        0.0 si ``recs_df`` no incluye recomendaciones para él). Si es ``None``, se evalúan los
        usuarios con al menos un positivo en ``test_df`` presentes en ``recs_df``.
    """
    if k <= 0:
        raise ValueError("k debe ser un entero positivo.")

    required_test = {"userId", "movieId", "rating"}
    missing_test = required_test.difference(test_df.columns)
    if missing_test:
        raise ValueError(f"test_df no contiene las columnas requeridas: {sorted(missing_test)}.")

    required_recs = {"userId", "movieId"}
    missing_recs = required_recs.difference(recs_df.columns)
    if missing_recs:
        raise ValueError(f"recs_df no contiene las columnas requeridas: {sorted(missing_recs)}.")

    # Filtrar solo positivos de usuarios relevantes para minimizar copias en RAM
    pos_mask = test_df["rating"].to_numpy() >= positive_threshold
    if eval_users is not None:
        eval_arr = np.unique(np.asarray(eval_users, dtype=np.int64))
        user_mask = np.isin(test_df["userId"].to_numpy(), eval_arr)
        pos_test = test_df.loc[pos_mask & user_mask, ["userId", "movieId"]]
    else:
        pos_test = test_df.loc[pos_mask, ["userId", "movieId"]]

    relevant_by_user: dict[int, set[int]] = {}
    if not pos_test.empty:
        for uid, group in pos_test.groupby("userId", sort=False)["movieId"]:
            relevant_by_user[int(uid)] = set(group.to_numpy().tolist())

    if eval_users is not None:
        target_users = [int(u) for u in dict.fromkeys(eval_users) if int(u) in relevant_by_user]
    else:
        if recs_df.empty:
            target_users = []
        else:
            rec_users = set(np.unique(recs_df["userId"].to_numpy()).tolist())
            target_users = sorted(u for u in relevant_by_user if u in rec_users)

    n_eval = len(target_users)
    p_key = f"Precision@{k}"
    r_key = f"Recall@{k}"
    n_key = f"NDCG@{k}"
    ee_key = f"NDCG@{k}_ee"

    if n_eval == 0:
        return {
            p_key: float("nan"),
            r_key: float("nan"),
            n_key: float("nan"),
            ee_key: float("nan"),
            "catalog_coverage": float("nan") if catalog_size is None else 0.0,
            "n_eval_users": 0.0,
        }

    target_arr = np.asarray(target_users, dtype=np.int64)
    recs_mask = np.isin(recs_df["userId"].to_numpy(), target_arr)
    recs_cols = [c for c in ("userId", "movieId", "rank", "score") if c in recs_df.columns]
    recs_filtered = recs_df.loc[recs_mask, recs_cols].copy()

    if not recs_filtered.empty:
        if "rank" in recs_filtered.columns:
            recs_filtered = recs_filtered.sort_values(["userId", "rank"], ascending=[True, True], kind="mergesort")
        elif "score" in recs_filtered.columns:
            recs_filtered = recs_filtered.sort_values(["userId", "score"], ascending=[True, False], kind="mergesort")
        recs_filtered = recs_filtered.drop_duplicates(subset=["userId", "movieId"], keep="first")

    recs_by_user: dict[int, list[int]] = {}
    if not recs_filtered.empty:
        for uid, group in recs_filtered.groupby("userId", sort=False)["movieId"]:
            recs_by_user[int(uid)] = group.to_numpy()[:k].tolist()

    # Precalcular descuentos log2(rank + 1) para rank = 1..k e IDCG acumulado
    discounts = 1.0 / np.log2(np.arange(2, k + 2, dtype=np.float64))
    idcg_lookup = np.cumsum(discounts)

    precisions = np.zeros(n_eval, dtype=np.float64)
    recalls = np.zeros(n_eval, dtype=np.float64)
    ndcgs = np.zeros(n_eval, dtype=np.float64)
    unique_recommended: set[int] = set()

    for idx_u, uid in enumerate(target_users):
        rel_items = relevant_by_user[uid]
        rec_items = recs_by_user.get(uid, [])
        if not rec_items:
            continue

        unique_recommended.update(rec_items)
        hits = 0
        dcg = 0.0
        for pos, movie_id in enumerate(rec_items):
            if movie_id in rel_items:
                hits += 1
                dcg += float(discounts[pos])

        if hits > 0:
            precisions[idx_u] = hits / float(k)
            recalls[idx_u] = hits / float(len(rel_items))
            ideal_hits = min(len(rel_items), k)
            ndcgs[idx_u] = dcg / float(idcg_lookup[ideal_hits - 1])

    ndcg_ee = float(np.std(ndcgs, ddof=1) / math.sqrt(n_eval)) if n_eval > 1 else float("nan")
    if catalog_size is not None and catalog_size > 0:
        coverage = float(len(unique_recommended) / catalog_size)
    else:
        coverage = float("nan")

    return {
        p_key: float(precisions.mean()),
        r_key: float(recalls.mean()),
        n_key: float(ndcgs.mean()),
        ee_key: ndcg_ee,
        "catalog_coverage": coverage,
        "n_eval_users": float(n_eval),
    }


def _evaluate_rating_errors_batched(
    model: Any,
    test_df: pd.DataFrame,
    warm_mask: np.ndarray,
    batch_size: int = 1_000_000,
) -> tuple[float, float, float, float, int, int]:
    """Evalúa RMSE y MAE (global y en pares en caliente) por lotes para cuidar la RAM."""
    n_total = len(test_df)
    if n_total == 0:
        return float("nan"), float("nan"), float("nan"), float("nan"), 0, 0

    sse_all = 0.0
    sae_all = 0.0
    sse_warm = 0.0
    sae_warm = 0.0
    n_warm = 0

    for start in range(0, n_total, batch_size):
        stop = min(start + batch_size, n_total)
        chunk_pairs = test_df.iloc[start:stop][["userId", "movieId"]]
        y_true = test_df.iloc[start:stop]["rating"].to_numpy(dtype=np.float64)
        y_pred = np.asarray(model.predict_ratings(chunk_pairs), dtype=np.float64).ravel()

        if y_pred.shape != y_true.shape:
            raise ValueError(
                f"predict_ratings devolvió {y_pred.shape[0]} valores para un lote de {y_true.shape[0]} pares."
            )
        if not np.all(np.isfinite(y_pred)):
            raise ValueError("predict_ratings devolvió valores NaN o infinitos.")

        diff = y_true - y_pred
        sse_all += float(np.dot(diff, diff))
        sae_all += float(np.abs(diff).sum())

        w_chunk = warm_mask[start:stop]
        w_count = int(w_chunk.sum())
        if w_count > 0:
            diff_w = diff[w_chunk]
            sse_warm += float(np.dot(diff_w, diff_w))
            sae_warm += float(np.abs(diff_w).sum())
            n_warm += w_count

    rmse_all = math.sqrt(sse_all / n_total)
    mae_all = sae_all / n_total
    rmse_warm = math.sqrt(sse_warm / n_warm) if n_warm > 0 else float("nan")
    mae_warm = (sae_warm / n_warm) if n_warm > 0 else float("nan")
    return rmse_all, mae_all, rmse_warm, mae_warm, n_total, n_warm


def evaluate_models(
    models: Sequence[Any],
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    k: int = TOP_K,
    positive_threshold: float = POSITIVE_THRESHOLD,
    context: dict[int, str] | None = None,
    eval_users: Sequence[int] | None = None,
    max_eval_users: int | None = None,
    seed: int = RANDOM_SEED,
    catalog_size: int | None = None,
    rating_batch_size: int = 1_000_000,
) -> pd.DataFrame:
    """Evalúa una lista de modelos ya entrenados sobre ``test_df``.

    Calcula ``RMSE`` y ``MAE`` (global sobre todo ``test_df`` y ``RMSE_caliente`` /
    ``MAE_caliente`` sobre pares con usuario y película conocidos en ``train_df``) únicamente
    para modelos con ``supports_rating_prediction = True`` (en los demás se reporta ``NaN``).

    Calcula ``Precision@K``, ``Recall@K``, ``NDCG@K``, ``NDCG@K_ee`` y ``catalog_coverage``
    para todos los modelos sobre el mismo conjunto de usuarios evaluables presentes en
    ``train_df`` con al menos una interacción positiva (``rating >= positive_threshold``) en
    ``test_df``.
    """
    if not models:
        raise ValueError("models no puede estar vacío.")

    train_users_arr = np.unique(train_df["userId"].to_numpy())
    train_items_arr = np.unique(train_df["movieId"].to_numpy())

    if eval_users is None:
        target_users = get_evaluable_users(
            train_df=train_df,
            test_df=test_df,
            positive_threshold=positive_threshold,
            max_users=max_eval_users,
            seed=seed,
        )
    else:
        pos_mask = test_df["rating"].to_numpy() >= positive_threshold
        pos_test_users = np.unique(test_df["userId"].to_numpy()[pos_mask])
        eligible_set = set(np.intersect1d(train_users_arr, pos_test_users, assume_unique=True).tolist())
        target_users = [int(u) for u in dict.fromkeys(eval_users) if int(u) in eligible_set]

    if not target_users:
        raise ValueError(
            "No existen usuarios evaluables (presentes en train_df con rating >= positive_threshold en test_df)."
        )

    eff_catalog_size = int(catalog_size) if catalog_size is not None else int(train_items_arr.size)

    # Subconjunto mínimo para ranking (evita copiar columnas no usadas en ml-32m)
    target_arr = np.asarray(target_users, dtype=np.int64)
    test_rank_mask = np.isin(test_df["userId"].to_numpy(), target_arr)
    test_for_rank = test_df.loc[test_rank_mask, ["userId", "movieId", "rating"]]

    # Máscara de pares en caliente (usuario y película conocidos en train) para RMSE/MAE
    any_rating_model = any(bool(getattr(m, "supports_rating_prediction", False)) for m in models)
    if any_rating_model:
        known_u = np.isin(test_df["userId"].to_numpy(), train_users_arr)
        known_i = np.isin(test_df["movieId"].to_numpy(), train_items_arr)
        warm_mask = known_u & known_i
    else:
        warm_mask = np.zeros(len(test_df), dtype=bool)

    rows: list[dict[str, Any]] = []
    for model in models:
        model_name = getattr(model, "name", model.__class__.__name__)
        supports_rating = bool(getattr(model, "supports_rating_prediction", False))
        t0 = time.perf_counter()

        model_rmse = float("nan")
        model_mae = float("nan")
        model_rmse_warm = float("nan")
        model_mae_warm = float("nan")
        n_rating_pairs = 0
        n_rating_pairs_warm = 0

        if supports_rating and not test_df.empty:
            (
                model_rmse,
                model_mae,
                model_rmse_warm,
                model_mae_warm,
                n_rating_pairs,
                n_rating_pairs_warm,
            ) = _evaluate_rating_errors_batched(
                model=model,
                test_df=test_df,
                warm_mask=warm_mask,
                batch_size=rating_batch_size,
            )

        recs_df = model.recommend(
            user_ids=target_users,
            k=k,
            exclude_seen=True,
            context=context,
        )
        ranking_metrics = evaluate_ranking(
            recs_df=recs_df,
            test_df=test_for_rank,
            k=k,
            positive_threshold=positive_threshold,
            catalog_size=eff_catalog_size,
            eval_users=target_users,
        )
        elapsed = time.perf_counter() - t0

        rows.append(
            {
                "modelo": model_name,
                "RMSE": model_rmse,
                "MAE": model_mae,
                "RMSE_caliente": model_rmse_warm,
                "MAE_caliente": model_mae_warm,
                f"Precision@{k}": ranking_metrics[f"Precision@{k}"],
                f"Recall@{k}": ranking_metrics[f"Recall@{k}"],
                f"NDCG@{k}": ranking_metrics[f"NDCG@{k}"],
                f"NDCG@{k}_ee": ranking_metrics[f"NDCG@{k}_ee"],
                "catalog_coverage": ranking_metrics["catalog_coverage"],
                "n_eval_users": int(ranking_metrics["n_eval_users"]),
                "n_rating_pairs": n_rating_pairs,
                "n_rating_pairs_caliente": n_rating_pairs_warm,
                "tiempo_eval_s": round(elapsed, 3),
            }
        )

    return pd.DataFrame(rows)


def run_metrics_self_test() -> dict[str, float]:
    """Ejecuta pruebas unitarias con valores verificados a mano para todas las métricas."""
    # 1) Verificación manual de RMSE y MAE
    y_t = np.array([4.0, 2.0, 5.0, 3.0], dtype=np.float32)
    y_p = np.array([3.5, 2.5, 4.0, 3.0], dtype=np.float32)
    # Errores: [-0.5, 0.5, -1.0, 0.0] -> MSE = (0.25 + 0.25 + 1.0 + 0.0)/4 = 0.375
    expected_rmse = math.sqrt(0.375)
    expected_mae = (0.5 + 0.5 + 1.0 + 0.0) / 4.0
    got_rmse = rmse(y_t, y_p)
    got_mae = mae(y_t, y_p)
    assert math.isclose(got_rmse, expected_rmse, rel_tol=1e-9), f"RMSE esperado {expected_rmse}, obtenido {got_rmse}"
    assert math.isclose(got_mae, expected_mae, rel_tol=1e-9), f"MAE esperado {expected_mae}, obtenido {got_mae}"

    # 2) Verificación manual de Precision@4, Recall@4, NDCG@4 y su error estándar con 2 usuarios
    # Usuario 1: relevantes = {10, 20} (rating 3.5 en ítem 30 NO es relevante).
    #   Recs top-4 = [10, 30, 20, 40] -> aciertos en pos 1 y 3 -> 2 aciertos.
    #   Precision@4 = 2/4 = 0.5; Recall@4 = 2/2 = 1.0
    #   DCG = 1/log2(2) + 1/log2(4) = 1.5; IDCG = 1/log2(2) + 1/log2(3)
    # Usuario 2: relevantes = {50, 60, 70}.
    #   Recs top-4 = [80, 50, 90, 100] -> acierto solo en pos 2 -> 1 acierto.
    #   Precision@4 = 1/4 = 0.25; Recall@4 = 1/3
    #   DCG = 1/log2(3); IDCG = 1/log2(2) + 1/log2(3) + 1/log2(4)
    # Usuario 3: solo tiene rating 3.0 en test -> NO debe entrar en evaluación.
    test_toy = pd.DataFrame(
        {
            "userId": np.array([1, 1, 1, 2, 2, 2, 3], dtype=np.int32),
            "movieId": np.array([10, 20, 30, 50, 60, 70, 10], dtype=np.int32),
            "rating": np.array([5.0, 4.0, 3.5, 4.5, 4.0, 5.0, 3.0], dtype=np.float32),
        }
    )
    recs_toy = pd.DataFrame(
        {
            "userId": np.array([1, 1, 1, 1, 2, 2, 2, 2, 3, 3], dtype=np.int32),
            "movieId": np.array([10, 30, 20, 40, 80, 50, 90, 100, 10, 20], dtype=np.int32),
            "score": np.array([0.9, 0.8, 0.7, 0.6, 0.9, 0.8, 0.7, 0.6, 0.9, 0.8], dtype=np.float32),
            "rank": np.array([1, 2, 3, 4, 1, 2, 3, 4, 1, 2], dtype=np.int16),
        }
    )

    res = evaluate_ranking(recs_toy, test_toy, k=4, positive_threshold=4.0, catalog_size=16)

    expected_p4 = (0.5 + 0.25) / 2.0
    expected_r4 = (1.0 + (1.0 / 3.0)) / 2.0
    ndcg_u1 = (1.0 + 1.0 / math.log2(4)) / (1.0 + 1.0 / math.log2(3))
    ndcg_u2 = (1.0 / math.log2(3)) / (1.0 + 1.0 / math.log2(3) + 1.0 / math.log2(4))
    expected_ndcg4 = (ndcg_u1 + ndcg_u2) / 2.0
    expected_ndcg4_ee = abs(ndcg_u1 - ndcg_u2) / 2.0  # std(ddof=1)/sqrt(2) para n=2
    expected_cov = 8.0 / 16.0

    assert int(res["n_eval_users"]) == 2, f"n_eval_users esperado 2, obtenido {res['n_eval_users']}"
    assert math.isclose(res["Precision@4"], expected_p4, rel_tol=1e-9)
    assert math.isclose(res["Recall@4"], expected_r4, rel_tol=1e-9)
    assert math.isclose(res["NDCG@4"], expected_ndcg4, rel_tol=1e-9)
    assert math.isclose(res["NDCG@4_ee"], expected_ndcg4_ee, rel_tol=1e-9)
    assert math.isclose(res["catalog_coverage"], expected_cov, rel_tol=1e-9)

    return {
        "rmse": got_rmse,
        "mae": got_mae,
        "Precision@4": res["Precision@4"],
        "Recall@4": res["Recall@4"],
        "NDCG@4": res["NDCG@4"],
        "NDCG@4_ee": res["NDCG@4_ee"],
        "catalog_coverage": res["catalog_coverage"],
    }
