"""Opt-in local CPU integration tests. No network, survey, or published outputs."""

import json
import os

import pytest

pytestmark = pytest.mark.skipif(
    os.getenv("DADBAN_ML_TESTS") != "1", reason="optional PyTorch integration"
)


def test_compact(tmp_path, monkeypatch):
    from nlp.chat import ENTRIES, Question, respond
    from nlp.local import Compact, train
    from nlp.runtime import engine

    model = tmp_path / "model"
    train(model, steps=2)
    compact = Compact(model)
    first = ENTRIES[0]
    scores, topic, prob = compact.rank(first.question)
    assert len(scores) == len(ENTRIES) and 0 <= prob <= 1 and topic
    monkeypatch.setenv("DADBAN_COMPACT", str(model))
    monkeypatch.setenv("DADBAN_ENGINE", "compact")
    engine.cache_clear()
    try:
        r = respond(Question(question=ENTRIES[1].question))
        assert r["action"] == "answer" and r["message"] == ENTRIES[1].answer
        assert r["inference"]["generation"] in ("verified", "evidence_fallback")
    finally:
        engine.cache_clear()


def prepared(tmp_path):
    from nlp.pipeline import prepare

    path = tmp_path / "fixture.jsonl"
    samples = [
        {
            "input": q,
            "output": "آزمون",
            "intent": label,
            "category": label,
            "reviewed": True,
            "language": "fa",
            "jurisdiction": "CA",
            "split": split,
        }
        for q, label, split in [
            ("یک", "family", "train"),
            ("دو", "ip", "train"),
            ("سه", "ip", "validation"),
            ("چهار", "family", "test"),
        ]
    ]
    path.write_text("".join(json.dumps(s) + "\n" for s in samples))
    out = tmp_path / "run"
    prepare(path, out, "fixture-only", "1")
    return out


def test_heads(tmp_path):
    from backend.aggregates import Evaluation
    from nlp.neural import Classifier, run

    out = prepared(tmp_path)
    for target in ("category", "intent"):
        run(out, target, epochs=1)
        assert len(Classifier(out / ("transformer-" + target)).predict(["یک"])) == 1
        Evaluation.model_validate(run(out, target, final=True))
        with pytest.raises(ValueError):
            run(out, target, final=True)


def test_adapter_and_retrieval_offline(tmp_path, monkeypatch):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import (
        BertConfig,
        BertModel,
        PreTrainedTokenizerFast,
        Qwen2Config,
        Qwen2ForCausalLM,
    )

    from nlp import pretrained
    from nlp.sources import ENTRIES

    gen = tmp_path / "generator"
    enc = tmp_path / "encoder"
    Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=16,
            hidden_size=16,
            num_attention_heads=2,
            num_key_value_heads=1,
            num_hidden_layers=1,
            intermediate_size=32,
            max_position_embeddings=2048,
            eos_token_id=2,
            bos_token_id=1,
        )
    ).save_pretrained(gen)
    BertModel(
        BertConfig(
            vocab_size=16,
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=32,
        )
    ).save_pretrained(enc)
    vocab = {"[PAD]": 0, "[UNK]": 1, "[EOS]": 2, "آزمون": 3}
    t = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    t.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=t, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]"
    )
    tokenizer.model_input_names = ["input_ids", "attention_mask"]
    tokenizer.chat_template = "{% for m in messages %}{{ m['content'] }} {% endfor %}"
    for path in [gen, enc]:
        tokenizer.save_pretrained(path)
    monkeypatch.setattr(pretrained, "check", lambda *a: None)
    out = prepared(tmp_path)
    adapter = tmp_path / "lora"
    pretrained.fit_adapter(out, tmp_path, adapter, 1)
    assert json.loads((adapter / "training.json").read_text())["count"] == 2
    monkeypatch.setenv("DADBAN_ADAPTER", str(adapter))
    model = pretrained.Pretrained(tmp_path)
    assert len(model.rank("آزمون")[0]) == len(ENTRIES)
    assert isinstance(model.generate("آزمون", ENTRIES[0]), str)
