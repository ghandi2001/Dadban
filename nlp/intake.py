"""Local assignment intake. No downloads, submissions or implicit licensing."""

import argparse
import csv
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .pipeline import digest, prepare, rows, write
from .text import normalize


class Part(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: Path
    sha256: str = Field(pattern="^[a-f0-9]{64}$")
    count: int = Field(gt=0)
    split: Literal["train", "validation", "test", "unsplit"]


class Approval(BaseModel):
    model_config = ConfigDict(
        extra="forbid", str_strip_whitespace=True, str_min_length=1
    )
    repository: str = Field(pattern=r"^[\w.-]+/[\w.-]+$")
    revision: str = Field(pattern="^[0-9a-f]{40}$")
    assignment_reference: str
    license_or_permission: str
    provenance: str
    split_decision: str
    language: str
    jurisdiction: str
    question_column: str
    answer_column: str
    parts: list[Part] = Field(min_length=1)


def read_source(spec):
    approved = Approval.model_validate_json(spec.read_text())
    for name in ("license_or_permission", "split_decision", "assignment_reference"):
        if getattr(approved, name).lower() in {
            "unknown",
            "undeclared",
            "unspecified",
            "pending",
            "none",
            "tbd",
        }:
            raise ValueError(f"Unresolved {name}")
    seen = set()
    items = []
    for part in approved.parts:
        path = spec.parent / part.path
        if digest(path.read_bytes()) != part.sha256 or part.sha256 in seen:
            raise ValueError("File digest mismatch or repeated input")
        seen.add(part.sha256)
        data = rows(path)
        if len(data) != part.count:
            raise ValueError("File row count mismatch")
        for index, row in enumerate(data):
            if approved.question_column not in row or approved.answer_column not in row:
                raise ValueError("Schema mismatch")
            role = "" if part.split == "unsplit" else part.split
            if row.get("split") and row["split"] != role:
                raise ValueError(
                    "Resolve conflicting split information before importing"
                )
            items.append(
                dict(
                    row,
                    input=row[approved.question_column],
                    output=row[approved.answer_column],
                    language=row.get("language") or approved.language,
                    jurisdiction=row.get("jurisdiction") or approved.jurisdiction,
                    split=role,
                    source_row=f"{part.sha256}:{index}",
                )
            )
    return approved, items


FIELDS = [
    "source_row",
    "question",
    "original_category",
    "reviewed_category",
    "intent",
    "group_id",
    "reviewed",
]


def annotate(spec, destination):
    _, items = read_source(spec)
    with destination.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for row in items:
            text = str(row["input"] or "")
            original = str(row.get("category") or "")

            def safe(s):
                return "'" + s if s.lstrip().startswith(("=", "+", "-", "@")) else s

            writer.writerow(
                {
                    "source_row": row["source_row"],
                    "question": safe(text),
                    "original_category": safe(original),
                    "reviewed": "false",
                }
            )


def ingest(spec, annotations, out):
    approved, items = read_source(spec)
    with annotations.open(encoding="utf-8-sig", newline="") as f:
        reviewed = list(csv.DictReader(f))
    lookup = {r["source_row"]: r for r in reviewed}
    if len(reviewed) != len(lookup) or set(lookup) != {r["source_row"] for r in items}:
        raise ValueError("Annotations do not correspond to this exact snapshot")
    for item in items:
        note = lookup[item["source_row"]]
        ok = normalize(note["reviewed"]) == "true"
        item["reviewed"] = ok
        item["intent"] = note["intent"] if ok else ""
        item["reviewed_category"] = note["reviewed_category"] if ok else ""
        if note["group_id"]:
            item["annotation_group"] = note["group_id"]
    out.mkdir(parents=True, exist_ok=False)
    snapshot = out / "input.jsonl"
    snapshot.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items)
    )
    write(out / "approval.json", approved.model_dump(mode="json"))
    return prepare(snapshot, out / "prepared", approved.repository, approved.revision)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("spec", type=Path)
    p.add_argument("annotations", type=Path)
    p.add_argument("--ingest", type=Path)
    opts = p.parse_args()
    if opts.ingest:
        print(ingest(opts.spec, opts.annotations, opts.ingest))
    else:
        annotate(opts.spec, opts.annotations)
