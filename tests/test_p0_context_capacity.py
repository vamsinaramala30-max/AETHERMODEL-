import threading

from aether.config import ModelConfig
from aether.core.llama_engine import EngineState, LlamaCppEngine


def _mock_ready_engine(n_ctx=4096):
    engine = LlamaCppEngine.__new__(LlamaCppEngine)
    engine.state = EngineState.READY
    engine.error = None
    engine._llm = object()
    engine._n_ctx = n_ctx
    engine._lock = threading.RLock()
    return engine


def test_model_config_rejects_unusable_context_values():
    try:
        ModelConfig(context_length=255)
        assert False, "ModelConfig should reject n_ctx below 256"
    except ValueError:
        pass

    try:
        ModelConfig(n_batch=0)
        assert False, "ModelConfig should reject n_batch below 1"
    except ValueError:
        pass


def test_generate_rejects_prompt_plus_output_over_context(monkeypatch):
    engine = _mock_ready_engine(n_ctx=256)
    monkeypatch.setattr(engine, "tokenize", lambda text, **kwargs: list(range(max(1, len(text) // 4))))

    result = engine.generate(
        prompt="x" * 1000,
        max_tokens=256,
        temperature=0.0,
        request_id="context-test",
    )

    assert result.success is False
    assert result.finish_reason == "length"
    assert "exceeding n_ctx=256" in result.error


def test_generate_accepts_prompt_within_context(monkeypatch):
    engine = _mock_ready_engine(n_ctx=4096)
    monkeypatch.setattr(engine, "tokenize", lambda text, **kwargs: list(range(max(1, len(text) // 4))))

    class FakeLlama:
        def create_chat_completion(self, **kwargs):
            return {
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
            }

    engine._llm = FakeLlama()

    result = engine.generate(
        prompt="short prompt",
        max_tokens=16,
        temperature=0.0,
        request_id="context-test",
    )

    assert result.success is True
    assert result.text == "ok"


def test_generate_skips_tokenization_when_utf8_bound_proves_context_fit(monkeypatch):
    engine = _mock_ready_engine(n_ctx=2048)

    def unexpected_tokenize(*args, **kwargs):
        raise AssertionError("safe short prompts should not need a preflight tokenize call")

    monkeypatch.setattr(engine, "tokenize", unexpected_tokenize)

    class FakeLlama:
        def create_chat_completion(self, **kwargs):
            return {
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
            }

    engine._llm = FakeLlama()
    result = engine.generate(
        prompt="What is AI?",
        max_tokens=64,
        temperature=0.0,
        request_id="fast-preflight",
    )

    assert result.success is True
    assert result.text == "ok"


def test_generate_uses_exact_tokenization_when_safe_bound_is_too_close(monkeypatch):
    engine = _mock_ready_engine(n_ctx=256)
    tokenized = []
    monkeypatch.setattr(
        engine,
        "tokenize",
        lambda text, **kwargs: tokenized.append(text) or list(range(max(1, len(text) // 4))),
    )

    class FakeLlama:
        def create_chat_completion(self, **kwargs):
            return {
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
            }

    engine._llm = FakeLlama()
    result = engine.generate(
        prompt="x" * 180,
        max_tokens=64,
        temperature=0.0,
        request_id="exact-preflight",
    )

    assert result.success is True
    assert len(tokenized) == 2
