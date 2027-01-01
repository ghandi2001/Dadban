"""Optional local artifact tests. These are source replay checks, not academic scores."""

import os
from pathlib import Path
from time import monotonic

import pytest

pytestmark = pytest.mark.skipif(
    os.getenv("DADBAN_INSTALLED_TESTS") != "1", reason="requires full offline artifacts"
)


def test_installed_topics():
    from backend.aggregates import Evaluation, Manifest
    from nlp.benchmark import TopicModel, load_data
    from nlp.bonyad import RUN, SHA, SOURCE
    from nlp.fetch_models import checksum

    assert checksum(SOURCE) == SHA
    meta, parts = load_data(RUN)
    Manifest.model_validate(meta)
    evaluation = Evaluation.model_validate_json((RUN / "evaluation.json").read_bytes())
    assert evaluation.model.dataset == meta["processed_sha256"]
    assert (
        evaluation.counts["accuracy"] == evaluation.counts["bleu"] == len(parts["test"])
    )
    topic = TopicModel(RUN / "classifier")
    assert len(topic.labels) == len(meta["categories"])
    assert {"relevance", "correctness"}.isdisjoint(evaluation.metrics)


@pytest.mark.parametrize(
    "adapter", [None, "artifacts/faq-lora", "artifacts/faq-lora-6"]
)
def test_pinned_models(monkeypatch, adapter):
    from nlp.chat import Context, Question, respond
    from nlp.runtime import engine
    from nlp.sources import ENTRIES

    monkeypatch.setenv("DADBAN_ENGINE", "pretrained")
    if adapter:
        assert Path(adapter, "training.json").exists()
        monkeypatch.setenv("DADBAN_ADAPTER", adapter)
    else:
        monkeypatch.delenv("DADBAN_ADAPTER", raising=False)
    engine.cache_clear()
    try:
        assert engine().name == "pretrained"
        for entry in ENTRIES:
            start = monotonic()
            result = respond(
                Question(question=entry.question, context=Context(country="CA")),
                confirmed=True,
            )
            print(
                adapter,
                entry.category,
                result["inference"]["generation"],
                round(monotonic() - start, 2),
                flush=True,
            )
            assert result["inference"]["generation"] in (
                "verified",
                "evidence_fallback",
            )
            assert result["action"] == "answer" and result["message"] == entry.answer
            assert [s["url"] for s in result["sources"]] == [entry.url]
    finally:
        engine.cache_clear()
