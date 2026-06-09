"""Optional TurboVec acceleration for DuckDB semantic search."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from loguru import logger

from chunkhound.providers.database.like_utils import escape_like_pattern


@dataclass
class _CachedIndex:
    signature: tuple[int, int | None, int | None]
    index: Any
    total: int


class TurboVecIndexCache:
    """Lazy in-process cache of TurboVec indexes over DuckDB embedding rows.

    DuckDB remains the durable source of truth. TurboVec is only used as an
    optional query accelerator and can be discarded at any time.
    """

    def __init__(self, *, bit_width: int = 4) -> None:
        self._bit_width = bit_width
        self._cache: dict[tuple[int, str, str, str | None], _CachedIndex] = {}
        self._id_map_index_cls: Any | None = None
        self._numpy: Any | None = None
        self._available: bool | None = None

    def clear(self) -> None:
        """Drop all cached TurboVec indexes."""
        self._cache.clear()

    def _load_runtime(self) -> bool:
        if self._available is not None:
            return self._available

        try:
            import numpy as np
            from turbovec import IdMapIndex
        except Exception as exc:
            logger.warning(
                "CHUNKHOUND_TURBOVEC_ENABLED is set, but turbovec could not be "
                f"imported: {exc}. Falling back to DuckDB vector search."
            )
            self._available = False
            return False

        self._numpy = np
        self._id_map_index_cls = IdMapIndex
        self._available = True
        return True

    @staticmethod
    def _path_clause(path_filter: str | None) -> tuple[str, list[Any], str | None]:
        if path_filter is None:
            return "", [], None
        escaped_path = escape_like_pattern(path_filter)
        return "AND f.path LIKE ? ESCAPE '\\'", [f"%{escaped_path}%"], path_filter

    def _signature(
        self,
        conn: Any,
        table_name: str,
        provider: str,
        model: str,
        path_filter: str | None,
    ) -> tuple[int, int | None, int | None]:
        path_clause, path_params, _ = self._path_clause(path_filter)
        row = conn.execute(
            f"""
            SELECT COUNT(*) AS count, MAX(e.id) AS max_id, SUM(e.chunk_id) AS chunk_sum
            FROM {table_name} e
            JOIN chunks c ON e.chunk_id = c.id
            JOIN files f ON c.file_id = f.id
            WHERE e.provider = ?
              AND e.model = ?
              {path_clause}
            """,
            [provider, model, *path_params],
        ).fetchone()
        return int(row[0] or 0), row[1], row[2]

    def _build_index(
        self,
        conn: Any,
        table_name: str,
        dims: int,
        provider: str,
        model: str,
        path_filter: str | None,
    ) -> _CachedIndex | None:
        if not self._load_runtime():
            return None

        path_clause, path_params, cache_path = self._path_clause(path_filter)
        signature = self._signature(conn, table_name, provider, model, path_filter)
        cache_key = (dims, provider, model, cache_path)
        cached = self._cache.get(cache_key)
        if cached is not None and cached.signature == signature:
            return cached

        rows = conn.execute(
            f"""
            SELECT e.chunk_id, e.embedding
            FROM {table_name} e
            JOIN chunks c ON e.chunk_id = c.id
            JOIN files f ON c.file_id = f.id
            WHERE e.provider = ?
              AND e.model = ?
              {path_clause}
            ORDER BY e.chunk_id
            """,
            [provider, model, *path_params],
        ).fetchall()
        if not rows:
            empty = _CachedIndex(signature=signature, index=None, total=0)
            self._cache[cache_key] = empty
            return empty

        np = self._numpy
        id_map_index_cls = self._id_map_index_cls
        if np is None or id_map_index_cls is None:
            return None

        vectors = np.ascontiguousarray(
            [list(row[1]) for row in rows],
            dtype=np.float32,
        )
        ids = np.ascontiguousarray([int(row[0]) for row in rows], dtype=np.uint64)
        index = id_map_index_cls(dim=dims, bit_width=self._bit_width)
        index.add_with_ids(vectors, ids)
        index.prepare()

        cached = _CachedIndex(signature=signature, index=index, total=len(rows))
        self._cache[cache_key] = cached
        logger.info(
            "Built TurboVec semantic index for "
            f"{provider}/{model} ({dims}D, path_filter={path_filter!r}, rows={len(rows)})"
        )
        return cached

    def search(
        self,
        conn: Any,
        table_name: str,
        dims: int,
        query_embedding: list[float],
        provider: str,
        model: str,
        *,
        limit: int,
        offset: int = 0,
        path_filter: str | None = None,
    ) -> tuple[list[tuple[int, float]], int] | None:
        """Return ordered ``(chunk_id, similarity)`` matches, or None on fallback."""
        if limit <= 0:
            return [], 0

        try:
            cached = self._build_index(
                conn, table_name, dims, provider, model, path_filter
            )
            if cached is None:
                return None
            if cached.index is None or cached.total == 0:
                return [], 0

            np = self._numpy
            if np is None:
                return None

            requested = min(cached.total, max(0, offset) + limit)
            if requested <= 0:
                return [], cached.total

            query = np.ascontiguousarray([query_embedding], dtype=np.float32)
            scores, ids = cached.index.search(query, requested)
            ranked = [
                (int(chunk_id), float(score))
                for chunk_id, score in zip(ids[0].tolist(), scores[0].tolist())
            ]
            return ranked[offset : offset + limit], cached.total
        except Exception as exc:
            logger.warning(f"TurboVec search failed; falling back to DuckDB: {exc}")
            return None
