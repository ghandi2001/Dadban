import os
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

from nlp.bonyad import REPO
from nlp.chat import TOPICS, Question, respond
from nlp.runtime import engine
from nlp.sources import ENTRIES

from .aggregates import Evaluation, Manifest
from .report import render

app = FastAPI(title="Dadban", version="0.1.0")


@app.exception_handler(RequestValidationError)
async def invalid(_, exc):
    return JSONResponse({"detail": "ورودی معتبر نیست."}, status_code=422)


@app.get("/api/v1/health")
def health():
    return {"status": "ok"}


@app.get("/api/v1/survey")
def survey():
    return FileResponse(
        Path(__file__).resolve().parents[1] / "docs/survey-fa.md",
        media_type="text/markdown",
        filename="dadban-survey-fa.md",
    )


def optional_file(name, model):
    path = os.getenv(name)
    if not path:
        return None
    try:
        return model.model_validate_json(Path(path).read_bytes()).model_dump(
            by_alias=True, exclude_none=True
        )
    except (OSError, ValidationError):
        raise HTTPException(503, "فایل پژوهش معتبر نیست.") from None


@app.get("/api/v1/overview")
def overview():
    ds = optional_file("DADBAN_MANIFEST", Manifest)
    ev = optional_file("DADBAN_EVALUATION", Evaluation)
    if (
        ds
        and ev
        and ev.get("model")
        and ds["source"] == REPO
        and ev["model"]["dataset"] != ds["processed_sha256"]
    ):
        raise HTTPException(503, "نتایج و داده‌های پژوهشی هم‌خوانی ندارند.")
    return {
        "topic_model": bool(os.getenv("DADBAN_TOPIC_MODEL"))
        and bool(ds and ds["source"] == REPO),
        "topics": TOPICS,
        "adapter": getattr(engine(), "adapter", None),
        "training": getattr(engine(), "training", None),
        "engine": engine().name if engine() else "lexical",
        "entries": [
            {
                "category": e.category,
                "question": e.question,
                "title": e.title,
                "url": e.url,
            }
            for e in ENTRIES
        ],
        "dataset": ds,
        "evaluation": ev,
    }


@app.get("/api/v1/report")
def report():
    return Response(
        content=render(overview()),
        media_type="text/markdown",
        headers={
            "Content-Disposition": "attachment; filename=dadban-report-fa.md",
            "Cache-Control": "no-store",
        },
    )


@app.post("/api/v1/chat")
def chat(payload: Question, response: Response):
    response.headers["Cache-Control"] = "no-store"
    return respond(payload)


class ResearchQuestion(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class Prediction(BaseModel):
    category: str | None
    confidence: float | None


@lru_cache(maxsize=1)
def topic_model(path, fingerprint):
    import json

    from nlp.benchmark import TopicModel

    if json.loads((path / "fit.json").read_text())["dataset"] != fingerprint:
        raise ValueError("Wrong topic checkpoint")
    return TopicModel(path)


@app.post("/api/v1/research/classify")
def classify(payload: ResearchQuestion, response: Response) -> Prediction:
    import re

    response.headers["Cache-Control"] = "no-store"
    folder = os.getenv("DADBAN_TOPIC_MODEL")
    ds = optional_file("DADBAN_MANIFEST", Manifest)
    if not folder or not ds or ds["source"] != REPO:
        raise HTTPException(503, "مدل پژوهشی در دسترس نیست.")
    if len(re.findall("[آ-ی]+", payload.question)) < 3:
        return Prediction(category=None, confidence=None)
    try:
        model = topic_model(Path(folder), ds["processed_sha256"])
        labels, confidence, _, matches = model.predict([payload.question])
    except (OSError, ValueError, KeyError):
        raise HTTPException(503, "فایل مدل پژوهشی معتبر نیست.") from None
    if not matches[0] or confidence[0] < 0.6:
        return Prediction(category=None, confidence=None)
    return Prediction(category=labels[0], confidence=confidence[0])


dist = Path(__file__).resolve().parents[1] / "frontend/dist"
if dist.is_dir():
    app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
