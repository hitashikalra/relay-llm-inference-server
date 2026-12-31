#!/usr/bin/env python3
"""Measure Relay completion latency and streaming time-to-first-token."""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path

import httpx


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * p)))
    return ordered[index]


async def run(args: argparse.Namespace) -> dict:
    semaphore = asyncio.Semaphore(args.concurrency)
    latencies: list[float] = []
    ttfts: list[float] = []
    errors: list[str] = []

    async with httpx.AsyncClient(timeout=args.timeout) as client:
        async def one(index: int) -> None:
            async with semaphore:
                started = time.perf_counter()
                try:
                    if args.stream:
                        first = None
                        async with client.stream(
                            "POST", f"{args.url.rstrip('/')}/v1/completions/stream",
                            json={"prompt": args.prompt, "max_new_tokens": args.max_new_tokens},
                        ) as response:
                            response.raise_for_status()
                            async for line in response.aiter_lines():
                                if line.startswith("data: ") and line != "data: [DONE]":
                                    first = time.perf_counter() - started
                                    break
                        if first is not None:
                            ttfts.append(first)
                    else:
                        response = await client.post(
                            f"{args.url.rstrip('/')}/v1/completions",
                            json={"prompt": args.prompt, "max_new_tokens": args.max_new_tokens},
                        )
                        response.raise_for_status()
                    latencies.append(time.perf_counter() - started)
                except Exception as exc:
                    errors.append(f"request {index}: {type(exc).__name__}: {exc}")

        await asyncio.gather(*(one(i) for i in range(args.requests)))

    report = {
        "url": args.url, "requests": args.requests, "concurrency": args.concurrency,
        "streaming": args.stream, "successful_requests": len(latencies),
        "failed_requests": len(errors), "latency_seconds": latencies,
        "latency_median_seconds": statistics.median(latencies) if latencies else None,
        "latency_p95_seconds": percentile(latencies, 0.95) if latencies else None,
        "ttft_seconds": ttfts,
        "ttft_median_seconds": statistics.median(ttfts) if ttfts else None,
        "ttft_p95_seconds": percentile(ttfts, 0.95) if ttfts else None,
        "errors": errors,
        "note": "Client-observed wall time; record model, hardware, warmup, and server configuration separately.",
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--prompt", default="Explain continuous batching in two sentences.")
    parser.add_argument("--requests", type=int, default=20)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("results/relay-benchmark.json"))
    args = parser.parse_args()
    if min(args.requests, args.concurrency, args.max_new_tokens) < 1:
        parser.error("requests, concurrency, and max-new-tokens must be positive")
    report = asyncio.run(run(args))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 1 if report["failed_requests"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
