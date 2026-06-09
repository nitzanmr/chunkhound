#!/usr/bin/env python3
"""Benchmark ChunkHound MCP search latency via stdio.

Spawns `uv run chunkhound mcp stdio` in the current working directory,
performs the MCP handshake, then runs timed search calls to produce
machine-local advisory latency figures.

Usage:
    uv run python scripts/benchmark_mcp_search.py

The codebase must already be indexed.  Run `uv run chunkhound index .` first
if needed.
"""

import asyncio
import os
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Allow importing the shared JSON-RPC client without installing the test package.
sys.path.insert(0, str(Path(__file__).parent.parent))

from tests.utils.subprocess_jsonrpc import SubprocessJsonRpcClient
from tests.utils.windows_subprocess import (
    create_subprocess_exec_safe,
    get_safe_subprocess_env,
)

# ── config ──────────────────────────────────────────────────────────────────
WARMUP_RUNS = 3
MEASURED_RUNS = 10
INIT_TIMEOUT = 30.0   # first call may wait for services to start
SEARCH_TIMEOUT = 15.0
SETTLE_DELAY = 2.0

REGEX_QUERIES = [
    "def complete",
    "RuntimeError",
    "async def",
    "import asyncio",
]

SEMANTIC_QUERIES = [
    "error handling in LLM providers",
    "database connection management",
    "MCP tool registration",
    "embedding vector search",
]
# ────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class SearchRunConfig:
    key: str
    label: str
    env: dict[str, str]


class BenchmarkStartupError(RuntimeError):
    """Raised when the benchmark cannot establish a valid MCP search session."""


def _launch_args() -> tuple[str, ...]:
    return ("uv", "run", "chunkhound", "mcp", "stdio")


def _semantic_run_configs() -> list[SearchRunConfig]:
    bit_width = os.getenv("CHUNKHOUND_BENCHMARK_TURBOVEC_BIT_WIDTH", "4")
    return [
        SearchRunConfig(
            key="duckdb",
            label="semantic duckdb",
            env={"CHUNKHOUND_TURBOVEC_ENABLED": "0"},
        ),
        SearchRunConfig(
            key=f"turbovec-q{bit_width}",
            label=f"semantic turbovec q{bit_width}",
            env={
                "CHUNKHOUND_TURBOVEC_ENABLED": "1",
                "CHUNKHOUND_TURBOVEC_BIT_WIDTH": bit_width,
            },
        ),
    ]


async def _launch_mcp_server(
    cwd: Path, env_overrides: dict[str, str] | None = None
) -> asyncio.subprocess.Process:
    env = get_safe_subprocess_env(os.environ.copy())
    if env_overrides:
        env.update(env_overrides)

    return await create_subprocess_exec_safe(
        *_launch_args(),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        cwd=str(cwd),
        env=env,
    )


def _require_search_tool(tools_result: dict[str, object]) -> list[str]:
    raw_tools = tools_result.get("tools")
    if not isinstance(raw_tools, list):
        raise BenchmarkStartupError(
            "tools/list response did not contain a valid tools array."
        )

    tools: dict[str, dict[str, Any]] = {
        tool["name"]: tool
        for tool in raw_tools
        if isinstance(tool, dict) and isinstance(tool.get("name"), str)
    }
    if "search" not in tools:
        raise BenchmarkStartupError(
            "'search' tool not found in tools/list response; "
            "benchmark requires MCP search."
        )

    search_schema = tools["search"].get("inputSchema", {})
    if not isinstance(search_schema, dict):
        return ["regex"]

    search_properties = search_schema.get("properties", {})
    if not isinstance(search_properties, dict):
        return ["regex"]

    search_type = search_properties.get("type", {})
    if not isinstance(search_type, dict):
        return ["regex"]

    raw_enum = search_type.get("enum", ["regex"])
    if not isinstance(raw_enum, list) or not all(
        isinstance(item, str) for item in raw_enum
    ):
        return ["regex"]

    return raw_enum


async def _settle_before_measurement(delay_seconds: float = SETTLE_DELAY) -> None:
    """Let stdio startup and caches settle before steady-state timing begins."""
    await asyncio.sleep(delay_seconds)


async def _handshake(client: SubprocessJsonRpcClient) -> list[str]:
    """MCP initialize + tools/list.  Returns available search type enum values."""
    await client.send_request(
        "initialize",
        {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "benchmark", "version": "1.0"},
        },
        timeout=INIT_TIMEOUT,
    )
    await client.send_notification("notifications/initialized")

    result = await client.send_request("tools/list", timeout=INIT_TIMEOUT)
    return _require_search_tool(result)


async def _timed_call(
    client: SubprocessJsonRpcClient, search_type: str, query: str
) -> float:
    """Return wall-clock milliseconds for one search call."""
    t0 = time.perf_counter()
    await client.send_request(
        "tools/call",
        {
            "name": "search",
            "arguments": {"type": search_type, "query": query, "page_size": 10},
        },
        timeout=SEARCH_TIMEOUT,
    )
    return (time.perf_counter() - t0) * 1000


async def _run_queries(
    client: SubprocessJsonRpcClient,
    queries: list[str],
    search_type: str,
) -> dict[str, list[float]]:
    """Warm up then measure each query. Returns {query: [times_ms]}."""
    results: dict[str, list[float]] = {}
    for query in queries:
        for _ in range(WARMUP_RUNS):
            await _timed_call(client, search_type, query)
        results[query] = [
            await _timed_call(client, search_type, query)
            for _ in range(MEASURED_RUNS)
        ]
    return results


def _pct(data: list[float], p: float) -> float:
    s = sorted(data)
    idx = p / 100 * (len(s) - 1)
    lo, hi = int(idx), min(int(idx) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def _print_block(label: str, times: list[float]) -> None:
    print(
        f"  {label:<22}  "
        f"mean={statistics.mean(times):6.1f}ms  "
        f"p50={_pct(times, 50):6.1f}ms  "
        f"p95={_pct(times, 95):6.1f}ms  "
        f"p99={_pct(times, 99):6.1f}ms  "
        f"n={len(times)}"
    )


def _speedup(baseline: list[float], candidate: list[float], percentile: float) -> float:
    candidate_pct = _pct(candidate, percentile)
    if candidate_pct == 0:
        return float("inf")
    return _pct(baseline, percentile) / candidate_pct


async def _measure_mcp_session(
    cwd: Path,
    *,
    env_overrides: dict[str, str] | None = None,
    include_regex: bool = False,
    semantic_label: str = "Semantic",
) -> tuple[list[str], list[float], list[float]]:
    proc = await _launch_mcp_server(cwd, env_overrides=env_overrides)

    client = SubprocessJsonRpcClient(proc)
    await client.start()

    try:
        available = await _handshake(client)
        print(f"Search types available: {available}")
        print(
            f"Settling for {SETTLE_DELAY:.1f}s before steady-state measurements...\n"
        )
        await _settle_before_measurement()

        regex_flat: list[float] = []
        semantic_flat: list[float] = []
        runs_label = f"{WARMUP_RUNS}+{MEASURED_RUNS}"

        if include_regex and "regex" in available:
            print(f"Regex  ({len(REGEX_QUERIES)} queries x {runs_label})...")
            r = await _run_queries(client, REGEX_QUERIES, "regex")
            for q, times in r.items():
                print(f"  '{q}': p50={_pct(times, 50):.1f}ms")
                regex_flat.extend(times)

        if "semantic" in available:
            print(
                f"\n{semantic_label} ({len(SEMANTIC_QUERIES)} queries x "
                f"{runs_label})..."
            )
            s = await _run_queries(client, SEMANTIC_QUERIES, "semantic")
            for q, times in s.items():
                print(f"  '{q}': p50={_pct(times, 50):.1f}ms")
                semantic_flat.extend(times)

        return available, regex_flat, semantic_flat
    finally:
        await client.close()


async def main() -> None:
    cwd = Path.cwd()
    print(f"Target directory : {cwd}")
    print(f"Warmup / measured: {WARMUP_RUNS} / {MEASURED_RUNS} runs per query\n")
    print("Note: benchmark numbers are advisory measurements for this machine only.\n")

    baseline = _semantic_run_configs()[0]
    print(f"Connecting to MCP server ({baseline.label})...")
    _available, regex_flat, semantic_duckdb = await _measure_mcp_session(
        cwd,
        env_overrides=baseline.env,
        include_regex=True,
        semantic_label="Semantic DuckDB",
    )

    semantic_by_run: dict[str, list[float]] = {baseline.label: semantic_duckdb}

    for run in _semantic_run_configs()[1:]:
        print("\n" + "-" * 72)
        print(f"Connecting to MCP server ({run.label})...")
        _available, _regex_unused, semantic_times = await _measure_mcp_session(
            cwd,
            env_overrides=run.env,
            include_regex=False,
            semantic_label=run.label.title(),
        )
        semantic_by_run[run.label] = semantic_times

    print("\n" + "=" * 72)
    print("RESULTS")
    print("=" * 72)
    if regex_flat:
        _print_block("regex", regex_flat)
    for label, times in semantic_by_run.items():
        if times:
            _print_block(label, times)

    comparison_candidates = [
        (label, times)
        for label, times in semantic_by_run.items()
        if label != baseline.label and times and semantic_duckdb
    ]
    if comparison_candidates:
        print("\n" + "-" * 72)
        print("Turbo quant comparison vs DuckDB semantic baseline")
        print("-" * 72)
        for label, times in comparison_candidates:
            print(
                f"  {label:<22}  "
                f"p50_speedup={_speedup(semantic_duckdb, times, 50):5.2f}x  "
                f"p95_speedup={_speedup(semantic_duckdb, times, 95):5.2f}x"
            )

    print("\n" + "-" * 72)
    print("Suggested ProvenAtScale.astro data-target values (manual input only)")
    print("(bar labels represent codebase scale, not validated claim evidence)")
    print("-" * 72)

    if regex_flat:
        r_p50 = round(_pct(regex_flat, 50))
        regex_p50 = _pct(regex_flat, 50)
        print(
            f'  1K files  row  -> data-target="{r_p50}"   '
            f"(regex p50 = {regex_p50:.1f}ms)"
        )
    if semantic_duckdb:
        s_p50 = round(_pct(semantic_duckdb, 50))
        s_p95 = round(_pct(semantic_duckdb, 95))
        semantic_p50 = _pct(semantic_duckdb, 50)
        semantic_p95 = _pct(semantic_duckdb, 95)
        print(
            f'  50K files row  -> data-target="{s_p50}"  '
            f"(DuckDB semantic p50 = {semantic_p50:.1f}ms)"
        )
        print(
            f'  50M+ LOC  row  -> data-target="{s_p95}"  '
            f"(DuckDB semantic p95 = {semantic_p95:.1f}ms)"
        )

    print()
    print("These are measurements on THIS machine against THIS codebase.")
    print("Use them as local guidance only, then validate any public scale claims")
    print("with independent evidence before updating site copy.")


def _run_cli() -> None:
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        raise
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    _run_cli()
