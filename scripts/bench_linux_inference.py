#!/usr/bin/env python3
"""Exercise the production llama.cpp engine against the verified GGUF on Linux."""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PROMPTS = (
    ("hello", "Hello"),
    ("what_is_ai", "What is AI?"),
    ("arithmetic", "2+2"),
    ("explain_python", "Explain Python"),
    ("capabilities", "What can you do?"),
)


def peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--n-ctx", type=int, default=2048)
    parser.add_argument("--n-batch", type=int, default=128)
    parser.add_argument("--n-threads", type=int, default=2)
    args = parser.parse_args()
    if min(args.max_tokens, args.n_ctx, args.n_batch, args.n_threads) < 1:
        parser.error("all numeric options must be positive")

    report: dict[str, Any] = {
        "status": "FAILED",
        "platform": sys.platform,
        "python_version": sys.version.split()[0],
        "runtime": "llama-cpp-python native GGUF; n_gpu_layers=0",
        "model_file": Path(args.model).name,
        "model_load_seconds": None,
        "peak_rss_mb": None,
        "max_tokens": args.max_tokens,
        "prompt_results": [],
        "streaming_result": None,
        "sequential_results": [],
        "error": None,
    }
    engine = None
    try:
        from aether.core.llama_engine import LlamaCppEngine

        load_start = time.perf_counter()
        engine = LlamaCppEngine(
            model_path=args.model,
            n_ctx=args.n_ctx,
            n_threads=args.n_threads,
            n_gpu_layers=0,
            n_batch=args.n_batch,
            verbose=False,
        )
        report["model_load_seconds"] = round(time.perf_counter() - load_start, 3)
        engine_info = engine.get_info()
        if not engine_info["loaded"] or engine_info["n_gpu_layers"] != 0:
            raise RuntimeError(f"Native CPU model did not reach READY: {engine_info}")
        report["engine"] = {
            "state": engine_info["state"],
            "backend": engine_info["backend"],
            "n_ctx": engine_info["n_ctx"],
            "n_batch": engine_info["n_batch"],
            "n_threads": engine_info["n_threads"],
            "n_gpu_layers": engine_info["n_gpu_layers"],
        }
        print(
            f"PASS native GGUF load: {report['model_load_seconds']}s; "
            f"backend={engine_info['backend']}; n_gpu_layers=0",
            flush=True,
        )

        for label, prompt in PROMPTS:
            started = time.perf_counter()
            result = engine.generate(
                prompt=prompt, max_tokens=args.max_tokens, temperature=0.0
            )
            elapsed = time.perf_counter() - started
            if not result.success or not result.text.strip():
                raise RuntimeError(
                    f"Generation failed for {label}: {result.error or 'empty output'}"
                )
            row = {
                "test": label,
                "input": prompt,
                "success": True,
                "elapsed_seconds": round(elapsed, 3),
                "generated_tokens": result.tokens_used,
                "tokens_per_second": result.tokens_per_second,
                "response": result.text,
            }
            report["prompt_results"].append(row)
            print(f"PASS prompt {label}: {result.text}", flush=True)

        prompt = PROMPTS[0][1]
        stream_started = time.perf_counter()
        first_chunk_at = None
        streamed_text = []
        streamed_tokens = 0
        for chunk in engine.stream_generate(
            prompt=prompt, max_tokens=args.max_tokens, temperature=0.0
        ):
            if chunk.get("error"):
                raise RuntimeError(f"Streaming failed: {chunk['error']}")
            delta = chunk.get("delta", "")
            if delta:
                if first_chunk_at is None:
                    first_chunk_at = time.perf_counter()
                streamed_text.append(delta)
            streamed_tokens = chunk.get("tokens_generated", streamed_tokens)
        stream_elapsed = time.perf_counter() - stream_started
        streamed_response = "".join(streamed_text).strip()
        if first_chunk_at is None or not streamed_response:
            raise RuntimeError("Streaming returned no text")
        report["streaming_result"] = {
            "input": prompt,
            "success": True,
            "time_to_first_token_ms": round((first_chunk_at - stream_started) * 1000, 2),
            "elapsed_seconds": round(stream_elapsed, 3),
            "generated_tokens": streamed_tokens,
            "tokens_per_second": round(streamed_tokens / max(stream_elapsed, 0.001), 2),
            "response": streamed_response,
        }
        print(
            "PASS streaming: "
            f"TTFT={report['streaming_result']['time_to_first_token_ms']}ms; "
            f"tokens/sec={report['streaming_result']['tokens_per_second']}",
            flush=True,
        )

        for index in range(10):
            label, prompt = PROMPTS[index % len(PROMPTS)]
            started = time.perf_counter()
            result = engine.generate(
                prompt=prompt, max_tokens=args.max_tokens, temperature=0.0
            )
            elapsed = time.perf_counter() - started
            if not result.success or not result.text.strip():
                raise RuntimeError(
                    f"Sequential request {index + 1} ({label}) failed: "
                    f"{result.error or 'empty output'}"
                )
            report["sequential_results"].append(
                {
                    "request": index + 1,
                    "test": label,
                    "input": prompt,
                    "success": True,
                    "elapsed_seconds": round(elapsed, 3),
                    "generated_tokens": result.tokens_used,
                    "tokens_per_second": result.tokens_per_second,
                }
            )
            print(
                f"PASS sequential request {index + 1}/10 ({label}): "
                f"{result.tokens_used} generated tokens",
                flush=True,
            )

        report["status"] = "COMPLETED"
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        print(f"FAIL Linux native inference: {report['error']}", file=sys.stderr, flush=True)
    finally:
        if engine is not None:
            try:
                engine.close()
            except Exception as exc:
                report["status"] = "FAILED"
                report["error"] = (
                    f"{report['error']}; " if report["error"] else ""
                ) + f"Engine close failed: {type(exc).__name__}: {exc}"
        report["peak_rss_mb"] = peak_rss_mb()
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(
            f"Peak process RSS: {report['peak_rss_mb']} MB; "
            f"report: {args.out}",
            flush=True,
        )

    return 0 if report["status"] == "COMPLETED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
