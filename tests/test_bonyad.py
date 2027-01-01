import json

import pytest
from httpx import ASGITransport, AsyncClient

from backend.aggregates import Manifest
from backend.main import app
from nlp.bonyad import prepare_source
from nlp.pipeline import rows


def row(i, q, a="پاسخ وکیل"):
    return {
        "ID": i,
        "question": q,
        "lawer_answ": [None, " ", a],
        "title": None,
        "category": "موضوع",
        "sub_category": None,
        "ai_answ": "غیرمجاز",
    }


def test_bonyad_privacy_and_groups(tmp_path):
    raw = [
        row(1, "متن \u2028 پرسش ۱۲"),
        row(2, "متن پرسش ۳۴"),
        row(3, "متن پرسش ۳۴"),
        row(4, "سؤال با پاسخ متعارض"),
        row(5, "سؤال با پاسخ متعارض", "متن دیگر"),
        row(6, "پرسش تماس ۰۹۱۲۳۴۵۶۷۸۹"),
        row(7, "پرسش بدون پاسخ", ""),
        row(8, "پرسش با اطلاعات فردی", "example@example.com"),
    ]
    m = prepare_source(raw, tmp_path / "one")
    Manifest.model_validate(m)
    assert m == prepare_source(raw, tmp_path / "two")
    assert m["quarantine"] == {
        "privacy_review": 2,
        "duplicate": 1,
        "conflict": 2,
        "missing_text": 1,
    }
    path = tmp_path / "one/records.jsonl"
    a, b = rows(path)
    assert a["answer"] == "پاسخ وکیل" and a["group_id"] == b["group_id"]
    assert a["split"] == b["split"] and not b["reviewed"]
    assert "غیرمجاز" not in path.read_text()


@pytest.mark.anyio
async def test_research_api_fails_closed(tmp_path, monkeypatch):
    monkeypatch.delenv("DADBAN_TOPIC_MODEL", raising=False)
    monkeypatch.delenv("DADBAN_MANIFEST", raising=False)
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        url = "/api/v1/research/classify"
        assert (
            await client.post(url, json={"question": "متن پرسش فارسی"})
        ).status_code == 503
        invalid = await client.post(url, json={"question": "PRIVATE" * 500})
        assert invalid.status_code == 422 and "PRIVATE" not in invalid.text
        prepare_source([row(1, "سؤال حقوقی")], tmp_path / "example")
        monkeypatch.setenv("DADBAN_MANIFEST", str(tmp_path / "example/manifest.json"))
        monkeypatch.setenv("DADBAN_TOPIC_MODEL", str(tmp_path))
        r = await client.post(url, json={"question": "?"})
        assert (
            r.json() == {"category": None, "confidence": None}
            and r.headers["cache-control"] == "no-store"
        )
        (tmp_path / "fit.json").write_text(json.dumps({"dataset": "mismatch"}))
        assert (
            await client.post(url, json={"question": "متن پرسش فارسی"})
        ).status_code == 503


def test_bad_range_rejected(tmp_path, monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace

    from nlp import fetch_models

    def fake(cmd, **kwargs):
        Path(cmd[-2]).write_bytes(b"bad")
        return SimpleNamespace(
            stdout=b"Content-Range: bytes 0-2/3\r\n", returncode=0, stderr=b""
        )

    monkeypatch.setattr(fetch_models.subprocess, "run", fake)
    with pytest.raises(ValueError, match="checksum"):
        fetch_models.download_ranges(
            "https://example.invalid", tmp_path / "test.part", "test", 3, "wrong"
        )
    assert not (tmp_path / "test.part").exists()
