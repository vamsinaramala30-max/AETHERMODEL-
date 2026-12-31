#!/usr/bin/env python3
"""Exercise the production llama.cpp engine against the verified GGUF on Linux."""
from __future__ import annotations

import argparse
import asyncio
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any
import uuid

ROOT = Path(__file__).resolve().parent.parent

PROMPTS = (
    ("hello", "Hello"),
    ("what_is_ai", "What is AI?"),
    ("arithmetic", "2+2"),
    ("explain_python", "Explain Python"),
    ("capabilities", "What can you do?"),
)

AGENT_PROMPTS = PROMPTS + (
    ("telugu_ai", "కృత్రిమ మేధస్సు అంటే ఏమిటి?"),
    ("telugu_python", "పైథాన్ అంటే ఏమిటి?"),
)


def peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def process_cpu_seconds() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return usage.ru_utime + usage.ru_stime


def benchmark_agent(engine, context_token_budget: int) -> list[dict[str, Any]]:
    from aether.agent.orchestrator import Orchestrator
    from aether.agent.state import AgentState
    from aether.agent.tool_registry import build_default_registry

    class RecordingEngine:
        def __init__(self, wrapped):
            self.wrapped = wrapped
            self.model_name = wrapped.model_name
            self.calls: list[dict[str, Any]] = []

        def count_tokens(self, text: str) -> int:
            return self.wrapped.count_tokens(text)

        def generate(self, **kwargs):
            started = time.perf_counter()
            result = self.wrapped.generate(**kwargs)
            self.calls.append(
                {
                    "elapsed_seconds": round(time.perf_counter() - started, 3),
                    "generated_tokens": result.tokens_used,
                    "tokens_per_second": result.tokens_per_second,
                    "success": result.success,
                }
            )
            return result

    recording_engine = RecordingEngine(engine)
    orchestrator = Orchestrator(
        engine=recording_engine,
        registry=build_default_registry(),
        memory_store=None,
        retrieval_engine=None,
        context_token_budget=context_token_budget,
    )
    results = []
    for label, prompt in AGENT_PROMPTS:
        state = AgentState(
            request_id=str(uuid.uuid4())[:8],
            conversation_id=f"linux-benchmark-{label}",
            user_input=prompt,
            user_id="benchmark",
        )
        before_cpu = process_cpu_seconds()
        started = time.perf_counter()

        async def run_request():
            events = []
            async for event in await orchestrator.run(state):
                events.append(event.stage.value)
            return events

        stages = asyncio.run(run_request())
        elapsed = time.perf_counter() - started
        if state.error or not state.final_response or not state.final_response.strip():
            raise RuntimeError(
                f"Agent orchestration failed for {label}: "
                f"{state.error or 'empty response'}"
            )
        prompt_calls = recording_engine.calls
        if not prompt_calls or any(not call["success"] for call in prompt_calls):
            raise RuntimeError(f"Agent generation failed for {label}: {prompt_calls}")
        response = state.final_response
        results.append(
            {
                "test": label,
                "input": prompt,
                "success": True,
                "intent": state.intent.value,
                "elapsed_seconds": round(elapsed, 3),
                "process_cpu_seconds": round(process_cpu_seconds() - before_cpu, 3),
                "generation_calls": prompt_calls,
                "stages": stages,
                "telugu_script_in_response": any(
                    "\u0c00" <= char <= "\u0c7f" for char in response
                ),
                "response": response,
            }
        )
        recording_engine.calls = []
        print(
            f"PASS agent {label}: {elapsed:.3f}s; "
            f"generations={len(prompt_calls)}; response={response}",
            flush=True,
        )
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--source-root", default=str(ROOT))
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--n-ctx", type=int, default=2048)
    parser.add_argument("--n-batch", type=int, default=128)
    parser.add_argument("--n-threads", type=int, default=2)
    args = parser.parse_args()
    if min(args.max_tokens, args.n_ctx, args.n_batch, args.n_threads) < 1:
        parser.error("all numeric options must be positive")
    source_root = Path(args.source_root).resolve()
    if not (source_root / "aether").is_dir():
        parser.error(f"source root does not contain aether/: {source_root}")
    sys.path.insert(0, str(source_root))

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
        "agent_results": [],
        "error": None,
    }
    engine = None
    try:
        import aether.agent.orchestrator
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

        direct_cpu_started = process_cpu_seconds()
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

        report["direct_inference_cpu_seconds"] = round(
            process_cpu_seconds() - direct_cpu_started, 3
        )
        agent_cpu_started = process_cpu_seconds()
        report["agent_results"] = benchmark_agent(
            engine, context_token_budget=args.n_ctx
        )
        report["agent_inference_cpu_seconds"] = round(
            process_cpu_seconds() - agent_cpu_started, 3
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
