import pytest

from serve.launch import UnavailableEngine


def test_missing_model_never_returns_a_canned_answer():
    engine = UnavailableEngine()
    assert engine.mode == "unavailable"
    with pytest.raises(RuntimeError, match="start PlixBi Local"):
        list(engine.stream([{"role": "user", "content": "Hi"}]))

