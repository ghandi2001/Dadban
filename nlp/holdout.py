"""Protect the starter retrieval corpus from accidental benchmark reuse."""

import re

from .sources import ENTRIES
from .text import normalize


def key(text):
    return " ".join(re.findall(r"\w+", normalize(text)))


def verify_cases(cases):
    starters = {key(x.question) for x in ENTRIES}
    answers = {key(x.answer) for x in ENTRIES}
    seen = set()
    ids = set()
    for case in cases:
        cid = case.get("case_id")
        if not cid or cid in ids:
            raise ValueError("Missing or repeated independent case ID")
        ids.add(cid)
        question = key(case["question"])
        if not question or question in starters or question in seen:
            raise ValueError("Empty, duplicate or starter question in evaluation")
        if key(case.get("reference") or "") in answers:
            raise ValueError("Reference duplicates a retrieval passage")
        if case.get("selected_category", "auto") != "auto":
            raise ValueError("Manual categories leak the target")
        seen.add(question)
    if not ids:
        raise ValueError("No cases")
