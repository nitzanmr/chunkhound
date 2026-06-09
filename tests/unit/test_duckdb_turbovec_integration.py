from pathlib import Path
from typing import Any

import pytest

from chunkhound.core.models import Chunk, File
from chunkhound.core.types.common import ChunkType, Language
from chunkhound.providers.database.duckdb_provider import DuckDBProvider


class FakeTurboVecCache:
    def __init__(self, matches: list[tuple[int, float]], total: int) -> None:
        self.matches = matches
        self.total = total
        self.calls: list[dict[str, Any]] = []
        self.cleared = False

    def clear(self) -> None:
        self.cleared = True

    def search(self, *args: Any, **kwargs: Any) -> tuple[list[tuple[int, float]], int]:
        del args
        self.calls.append(kwargs)
        return self.matches, self.total


def _seed_chunks(provider: DuckDBProvider) -> list[int]:
    file_id = provider.insert_file(
        File(
            path="src/example.py",
            mtime=1.0,
            language=Language.PYTHON,
            size_bytes=100,
        )
    )
    chunk_ids = []
    for symbol, code in [
        ("alpha", "def alpha():\n    return 'a'"),
        ("beta", "def beta():\n    return 'b'"),
    ]:
        chunk_ids.append(
            provider.insert_chunk(
                Chunk(
                    symbol=symbol,
                    start_line=1,
                    end_line=2,
                    code=code,
                    chunk_type=ChunkType.FUNCTION,
                    file_id=file_id,
                    language=Language.PYTHON,
                )
            )
        )
    provider.insert_embeddings_batch(
        [
            {
                "chunk_id": chunk_ids[0],
                "provider": "test",
                "model": "mini",
                "embedding": [1.0, 0.0, 0.0],
                "dims": 3,
            },
            {
                "chunk_id": chunk_ids[1],
                "provider": "test",
                "model": "mini",
                "embedding": [0.0, 1.0, 0.0],
                "dims": 3,
            },
        ]
    )
    return chunk_ids


def test_search_semantic_uses_turbovec_cache_when_enabled(tmp_path: Path) -> None:
    pytest.importorskip("duckdb")

    provider = DuckDBProvider(db_path=tmp_path / "db.duckdb", base_directory=tmp_path)
    provider.connect()
    try:
        first_id, second_id = _seed_chunks(provider)
        fake_cache = FakeTurboVecCache(
            matches=[(second_id, 0.98), (first_id, 0.72)], total=2
        )
        provider_any: Any = provider
        provider_any._turbovec_cache = fake_cache

        results, pagination = provider.search_semantic(
            [0.0, 1.0, 0.0],
            provider="test",
            model="mini",
            page_size=2,
            offset=0,
        )

        assert [result["chunk_id"] for result in results] == [second_id, first_id]
        assert [result["similarity"] for result in results] == [0.98, 0.72]
        assert pagination == {
            "offset": 0,
            "page_size": 2,
            "has_more": False,
            "next_offset": None,
            "total": 2,
        }
        assert fake_cache.calls[0]["path_filter"] is None
    finally:
        provider.disconnect(skip_checkpoint=True)


def test_search_by_embedding_uses_turbovec_cache_when_enabled(tmp_path: Path) -> None:
    pytest.importorskip("duckdb")

    provider = DuckDBProvider(db_path=tmp_path / "db.duckdb", base_directory=tmp_path)
    provider.connect()
    try:
        first_id, second_id = _seed_chunks(provider)
        fake_cache = FakeTurboVecCache(matches=[(second_id, 0.91)], total=2)
        provider_any: Any = provider
        provider_any._turbovec_cache = fake_cache

        results = provider.search_by_embedding(
            [0.0, 1.0, 0.0],
            provider="test",
            model="mini",
            limit=1,
            path_filter="src",
        )

        assert [result["chunk_id"] for result in results] == [second_id]
        assert results[0]["score"] == 0.91
        assert fake_cache.calls[0]["path_filter"] == "src"
        assert first_id != second_id
    finally:
        provider.disconnect(skip_checkpoint=True)


def test_embedding_insert_clears_turbovec_cache(tmp_path: Path) -> None:
    pytest.importorskip("duckdb")

    provider = DuckDBProvider(db_path=tmp_path / "db.duckdb", base_directory=tmp_path)
    provider.connect()
    try:
        fake_cache = FakeTurboVecCache(matches=[], total=0)
        provider_any: Any = provider
        provider_any._turbovec_cache = fake_cache
        _seed_chunks(provider)
        assert fake_cache.cleared is True
    finally:
        provider.disconnect(skip_checkpoint=True)
