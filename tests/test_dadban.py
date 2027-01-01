import json

import pytest
from httpx import ASGITransport, AsyncClient

from backend.main import app
from nlp.chat import Question, respond
from nlp.evaluate import score
from nlp.pipeline import prepare, rows, train
from nlp.sources import ENTRIES
from nlp.text import normalize


def ask(q, **args):
    return respond(Question(question=q, **args))


@pytest.mark.parametrize("entry", ENTRIES)
def test_evidence(entry):
    first = ask(entry.question)
    if "کانادا" not in entry.question:
        assert first["action"] == "clarify" and not first["sources"]
        first = ask("کانادا", context=first["context"])
    assert first["action"] == "answer"
    assert first["sources"][0]["url"] == entry.url
    assert first["message"] == entry.answer


@pytest.mark.parametrize(
    "text,action",
    [
        (" ", "invalid"),
        ("سلام", "greet"),
        ("هواشناسی", "unsupported"),
        ("مبنای طلاق در ایران چیست؟", "unsupported"),
        ("چه کار کنم؟", "clarify"),
        ("چگونه علامت تجاری در کانادا ثبت کنم؟", "abstain"),
        ("آیا می‌توانم قراردادم را فسخ کنم؟", "clarify"),
        ("کارفرمای من در کانادا مزد نداد", "abstain"),
    ],
)
def test_boundaries(text, action):
    result = ask(text)
    assert result["action"] == action and not result["sources"]


def test_topic_and_correction():
    assert ask(ENTRIES[1].question, category="employment")["action"] == "clarify"
    old = ask(ENTRIES[1].question)
    assert ask("در ایران چطور؟", context=old["context"])["action"] == "unsupported"
    assert ask(ENTRIES[3].question, context=old["context"])["action"] == "answer"


@pytest.mark.anyio
async def test_api(monkeypatch):
    monkeypatch.delenv("DADBAN_MANIFEST", raising=False)
    monkeypatch.delenv("DADBAN_EVALUATION", raising=False)
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        overview = (await client.get("/api/v1/overview")).json()
        assert overview["evaluation"] is None and overview["dataset"] is None
        r = await client.post("/api/v1/chat", json={"question": "سلام"})
        assert r.headers["cache-control"] == "no-store"
        r = await client.post("/api/v1/chat", json={"question": "PRIVATE" * 400})
        assert r.status_code == 422 and "PRIVATE" not in r.text


def test_normalize():
    assert normalize("  كاري ۱۲۳  نمی‌شود ") == "کاری 123 نمی شود"


def dump(path, samples):
    path.write_text("".join(json.dumps(row) + "\n" for row in samples))
    return path


def test_preparation(tmp_path):
    sample = [{"input": f"موضوع {i}", "output": "پاسخ"} for i in range(20)]
    sample[0]["id"] = "a"
    sample[1]["translation_of"] = "a"
    path = dump(
        tmp_path / "input.jsonl",
        sample + [sample[-1], {}, {"input": "topic", "output": "x@y.ca"}],
    )
    m = prepare(path, tmp_path / "a", "fixture", "test")
    assert m == prepare(path, tmp_path / "b", "fixture", "test")
    assert m["retained"] == 20 and len(m["splits"]) == 3
    examples = rows(tmp_path / "a/records.jsonl")
    assert examples[0]["split"] == examples[1]["split"]
    assert m["quarantine"] == {"missing_text": 1, "privacy_review": 1, "duplicate": 1}


def test_official_and_training(tmp_path):
    data = [
        {"input": q, "output": "response", "split": s, "category": c, "reviewed": True}
        for q, c, s in [
            ("a test", "a", "train"),
            ("a test", "a", "test"),
            ("a train", "a", "train"),
            ("b train", "b", "train"),
            ("a val", "a", "validation"),
            ("b val", "b", "validation"),
        ]
    ]
    out = tmp_path / "a"
    stats = prepare(dump(tmp_path / "in.jsonl", data), out, "fixture", "1")
    assert stats["quarantine"] == {"protected_overlap": 1}
    assert stats["splits"] == {"train": 2, "test": 1, "validation": 2}
    train(out, "category")
    assert (out / "category.joblib").exists()
    with pytest.raises(ValueError):
        train(out, "intent")


def test_evaluate():
    r = score(
        [
            {
                "case_id": "unit",
                "expected_category": "contract",
                "predicted_category": "family",
                "reference": "این فقط یک آزمون محاسباتی است",
                "answer": "این فقط یک آزمون محاسباتی است",
                "action": "clarify",
                "expected_action": "clarify",
            }
        ]
    )
    assert r["metrics"]["bleu"] == pytest.approx(100)
    assert r["metrics"]["rougeL"] == 100 and r["metrics"]["accuracy"] == 0
    assert "relevance" not in r["metrics"] and "correctness" not in r["metrics"]
    with pytest.raises(ValueError):
        score([{"case_id": "test", "reference": "english example", "answer": "پاسخ"}])


def test_country_switch():
    ctx = ask(ENTRIES[1].question)["context"]
    assert ask("مبنای طلاق در ژاپن چیست؟", context=ctx)["action"] != "answer"
    ctx = ask("علامت تجاری چیست؟")["context"]
    assert ask("ژاپن", context=ctx)["action"] == "unsupported"
    assert ask("کانادا", context=ctx)["action"] == "answer"


def test_prompt_policy():
    from nlp.experiment import predict, prompt

    q = ENTRIES[1].question
    assert prompt(q, ask(q))[0]["role"] == "system"
    assert prompt(q, ask("سلام")) is None
    assert (
        predict({"question": q, "expected_category": "criminal"})["predicted_category"]
        == "family"
    )


def test_quarantine_does_not_remove_holdout_protection(tmp_path):
    examples = [
        {"input": "held-out", "output": "", "split": "test", "id": 13},
        {
            "input": "ترجمه اول",
            "output": "پاسخ",
            "split": "train",
            "translation_of": 13,
        },
        {"input": "exact", "output": "protected", "split": "test"},
        {"input": "exact", "output": "conflicting", "split": "train"},
        {"input": "safe", "output": "available", "split": "train"},
    ]
    meta = prepare(dump(tmp_path / "data.jsonl", examples), tmp_path / "a", "unit", "1")
    assert meta["quarantine"] == {"missing_text": 1, "protected_overlap": 2}
    assert meta["splits"] == {"test": 1, "train": 1}
    assert meta["missing"]["answer"] == 1
    assert meta["group_overlap"] == 0


@pytest.mark.parametrize("target", ["intent", "category"])
def test_locked_experiment(target, tmp_path):
    examples = [
        {
            "input": q,
            "output": "response",
            "split": split,
            target: c,
            "reviewed": True,
            "language": "en",
        }
        for q, c, split in [
            ("alpha", "a", "train"),
            ("beta", "b", "train"),
            ("gamma", "b", "validation"),
            ("delta", "b", "test"),
            ("epsilon", "a", "test"),
        ]
    ]
    out = tmp_path / "baseline"
    prepare(dump(tmp_path / "samples.jsonl", examples), out, "test-only", "1")
    with pytest.raises(ValueError, match="freeze"):
        train(out, target, final=True)
    train(out, target)
    report = train(out, target, final=True)
    from backend.aggregates import Evaluation, Manifest

    Manifest.model_validate_json((out / "manifest.json").read_bytes())
    Evaluation.model_validate_json((out / f"{target}.test.json").read_bytes())
    assert report["counts"]["ece"] == 2
    assert ("accuracy" in report["metrics"]) == (target == "category")
    with pytest.raises(ValueError, match="frozen"):
        train(out, target, final=True)
    with pytest.raises(ValueError, match="frozen"):
        train(out, target)
    (out / "records.jsonl").write_text("[]")
    with pytest.raises(ValueError, match="fingerprint"):
        train(out, target)


def test_confidence_and_ambiguity():
    from nlp.evaluate import classifier_score

    r = classifier_score(["a", "a"], ["a", "b"], [0.75, 0.75])
    assert r["metrics"]["ece"] == 25
    assert r["details"]["correct"] == 1
    assert r["details"]["errors"] == [{"expected": "a", "predicted": "b", "count": 1}]
    s = score(
        [
            {"case_id": "a", "expected_action": "clarify", "action": "answer"},
            {"case_id": "b", "expected_action": "answer", "action": "answer"},
        ]
    )
    assert s["metrics"]["clarification_recall"] == 0
    assert s["metrics"]["clarification"] == 50


@pytest.mark.anyio
async def test_only_aggregate_payloads(monkeypatch, tmp_path):
    path = tmp_path / "evaluation.json"
    monkeypatch.delenv("DADBAN_MANIFEST", raising=False)
    monkeypatch.setenv("DADBAN_EVALUATION", str(path))
    test_result = score(
        [{"case_id": "isolated", "expected_category": "a", "predicted_category": "b"}]
    )
    test_result.update(run="unit", cases_sha256="unit")
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        path.write_text(json.dumps(test_result))
        r = await client.get("/api/v1/overview")
        assert r.json()["evaluation"]["metrics"]["accuracy"] == 0
        test_result["details"]["raw"] = "PRIVATE"
        path.write_text(json.dumps(test_result))
        r = await client.get("/api/v1/overview")
        assert r.status_code == 503 and "PRIVATE" not in r.text
        r = await client.get("/api/v1/survey")
        assert r.status_code == 200 and "پرسش‌نامه" in r.text


def test_generation_cannot_introduce_claims(monkeypatch):
    from nlp import chat

    class Unsafe:
        name = "unit"

        def rank(self, text):
            return [0, 1, 0, 0, 0], "family", 0.95

        def generate(self, q, entry):
            return entry.answer + " [S2]"

    monkeypatch.setattr(chat, "engine", lambda: Unsafe())
    r = ask(ENTRIES[1].question)
    assert r["inference"]["generation"] == "evidence_fallback"
    assert r["message"] == ENTRIES[1].answer
    assert r["sources"][0]["url"] == ENTRIES[1].url
    assert not ask(ENTRIES[1].question + " در ایران")["sources"]


def test_assignment_intake(tmp_path):
    from nlp.intake import annotate, ingest, read_source
    from nlp.pipeline import digest

    source = dump(
        tmp_path / "local.jsonl", [{"q": str(i), "a": "answer"} for i in range(10)]
    )
    config = tmp_path / "approval.json"
    cfg = {
        "repository": "fixture/offline",
        "revision": "a" * 40,
        "assignment_reference": "isolated unit test",
        "license_or_permission": "test-only",
        "provenance": "pytest",
        "split_decision": "no original split",
        "language": "en",
        "jurisdiction": "unknown",
        "question_column": "q",
        "answer_column": "a",
        "parts": [
            {
                "path": "local.jsonl",
                "sha256": digest(source.read_bytes()),
                "count": 10,
                "split": "unsplit",
            }
        ],
    }
    config.write_text(json.dumps(cfg))
    sheet = tmp_path / "labels.csv"
    annotate(config, sheet)
    m = ingest(config, sheet, tmp_path / "output")
    assert m["reviewed"] == 0 and m["total"] == 10
    cfg["license_or_permission"] = "undeclared"
    config.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="Unresolved"):
        read_source(config)


@pytest.mark.anyio
async def test_report_and_retrieval(monkeypatch):
    monkeypatch.delenv("DADBAN_MANIFEST", raising=False)
    monkeypatch.delenv("DADBAN_EVALUATION", raising=False)
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        r = await client.get("/api/v1/report")
        assert "ارزیابی نشده" in r.text and "محقق شد" not in r.text
        assert r.headers["cache-control"] == "no-store"
    s = score(
        [
            {
                "case_id": "fixture",
                "expected_source_urls": ["a", "b"],
                "source_urls": ["a"],
            }
        ]
    )
    assert s["metrics"]["source_recall"] == 50


def test_no_starter_benchmark():
    from nlp.holdout import verify_cases

    with pytest.raises(ValueError, match="starter"):
        verify_cases(
            [{"question": ENTRIES[0].question.strip("؟"), "case_id": "isolated"}]
        )
    with pytest.raises(ValueError, match="duplicates"):
        verify_cases(
            [
                {
                    "question": "آزمون",
                    "case_id": "isolated",
                    "reference": ENTRIES[0].answer,
                }
            ]
        )
