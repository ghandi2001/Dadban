"""Score frozen independent Persian cases. Only publish aggregates."""

import argparse
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from sacrebleu.metrics import BLEU
from sklearn.metrics import classification_report

from .holdout import verify_cases
from .pipeline import digest, rows, write
from .text import tokens


def overlap(a, b, n):
    def grams(t):
        return Counter(zip(*(t[i:] for i in range(n))))

    x, y = grams(a), grams(b)
    return 2 * sum((x & y).values()) / max(1, sum(x.values()) + sum(y.values()))


def rouge_l(a, b):
    prev = [0] * (len(b) + 1)
    for word in a:
        current = [0]
        for i, other in enumerate(b):
            current.append(
                prev[i] + 1 if word == other else max(prev[i + 1], current[-1])
            )
        prev = current
    return 2 * prev[-1] / max(1, len(a) + len(b))


def classifier_score(gold, pred, confidence=None, target="category"):
    """Top-label ECE and grouped errors without raw questions."""
    if not gold or len(gold) != len(pred):
        raise ValueError("Missing or mismatched predictions")
    correct = [int(g == p) for g, p in zip(gold, pred)]
    n = len(gold)
    accuracy = sum(correct) / n
    z = 1.959963984540054
    midpoint = accuracy + z**2 / (2 * n)
    radius = z * (accuracy * (1 - accuracy) / n + z**2 / (4 * n * n)) ** 0.5
    interval = [
        max(0, min(100, 100 * (midpoint + sign * radius) / (1 + z**2 / n)))
        for sign in (-1, 1)
    ]
    report = classification_report(gold, pred, output_dict=True, zero_division=0)
    detail = {
        "target": target,
        "classes": report,
        "accuracy_wilson_95": interval,
        "correct": sum(correct),
        "errors": [
            {"expected": a, "predicted": b, "count": v}
            for (a, b), v in Counter(
                (a, b) for a, b in zip(gold, pred) if a != b
            ).most_common()
        ],
    }
    prefix = "" if target == "category" else "intent_"
    metrics = {prefix + "accuracy": 100 * accuracy}
    for key in ("precision", "recall", "f1-score"):
        metrics[prefix + key] = 100 * report["macro avg"][key]
    if confidence is not None:
        if len(confidence) != n or any(not 0 <= c <= 1 for c in confidence):
            raise ValueError("Invalid confidence vector")
        buckets = defaultdict(list)
        for prob, correctness in zip(confidence, correct):
            buckets[min(9, int(prob * 10))].append((prob, correctness))
        calibration = []
        for i, items in sorted(buckets.items()):
            probability = sum(v[0] for v in items) / len(items)
            observed = sum(v[1] for v in items) / len(items)
            calibration.append(
                {
                    "bin": i,
                    "count": len(items),
                    "confidence": probability,
                    "accuracy": observed,
                }
            )
        detail["calibration"] = calibration
        metrics["ece"] = (
            100
            * sum(
                b["count"] * abs(b["accuracy"] - b["confidence"]) for b in calibration
            )
            / n
        )
    return {"metrics": metrics, "counts": dict.fromkeys(metrics, n), "details": detail}


def score(cases, survey=()):
    result = {}
    counts = {}
    detail = {}
    ids = {x["case_id"] for x in cases}
    if len(ids) != len(cases) or not all(ids) or not ids:
        raise ValueError("Require distinct, nonempty test case IDs.")

    def metric(k, values):
        if values:
            result[k] = 100 * sum(values) / len(values)
            counts[k] = len(values)

    classified = [x for x in cases if x.get("expected_category")]
    if classified:
        if any(x.get("selected_category", "auto") != "auto" for x in classified):
            raise ValueError("Manual category hints invalidate automatic evaluation.")
        gold = [x["expected_category"] for x in classified]
        pred = [x["predicted_category"] for x in classified]
        classification = classifier_score(gold, pred)
        result.update(classification["metrics"])
        counts.update(classification["counts"])
        detail.update(classification["details"])
    ambiguous = [x for x in cases if x.get("expected_action") == "clarify"]
    clear = [
        x
        for x in cases
        if x.get("expected_action") and x["expected_action"] != "clarify"
    ]
    metric("clarification_recall", [x["action"] == "clarify" for x in ambiguous])
    metric("unnecessary_clarification", [x["action"] == "clarify" for x in clear])
    metric(
        "action_accuracy",
        [x["action"] == x["expected_action"] for x in ambiguous + clear],
    )
    metric(
        "clarification",
        [
            (x["expected_action"] == "clarify") == (x["action"] == "clarify")
            for x in cases
            if x.get("expected_action")
        ],
    )
    with_sources = [c for c in cases if c.get("expected_source_urls")]
    if any(
        not isinstance(c["expected_source_urls"], list)
        or not isinstance(c.get("source_urls"), list)
        for c in with_sources
    ):
        raise ValueError("Source references must be lists")
    metric(
        "source_recall",
        [
            len(set(c["expected_source_urls"]) & set(c["source_urls"]))
            / len(set(c["expected_source_urls"]))
            for c in with_sources
        ],
    )
    qa = [x for x in cases if x.get("reference")]
    if qa:
        refs = [tokens(x["reference"]) for x in qa]
        preds = [tokens(x["answer"]) for x in qa]
        if any(not re.search("[آ-ی]", x["reference"]) for x in qa):
            raise ValueError("Persian references required")
        bleu = BLEU(tokenize="none", smooth_method="exp")
        result["bleu"] = bleu.corpus_score(
            [" ".join(p) for p in preds], [[" ".join(r) for r in refs]]
        ).score
        counts["bleu"] = len(refs)
        detail["bleu_signature"] = str(bleu.get_signature())
        for n in [1, 2]:
            metric(f"rouge{n}", [overlap(a, b, n) for a, b in zip(preds, refs)])
        metric("rougeL", [rouge_l(a, b) for a, b in zip(preds, refs)])
        ratings = [x.get("expert_score") for x in qa]
        if any(v is not None and v not in (0, 1, 2) for v in ratings):
            raise ValueError("Expert rubric is 0, 1 or 2")
        if all(v is not None for v in ratings):
            metric("correctness", [v == 2 for v in ratings])
    seen = set()
    q1 = []
    by_participant = defaultdict(list)
    for row in survey:
        pair = (row["participant"], row["case_id"])
        if not pair[0] or pair[1] not in ids or pair in seen:
            raise ValueError("Unmatched or duplicate survey response")
        seen.add(pair)
        if row.get("q1") in (None, ""):
            continue
        rating = int(str(row["q1"]))
        if not 1 <= rating <= 5:
            raise ValueError("Invalid Q1 rating")
        q1.append(rating)
        by_participant[pair[0]].append(rating >= 4)
    metric("relevance", [v >= 4 for v in q1])
    if survey:
        detail["survey"] = {
            "participants": len({p for p, _ in seen}),
            "positive": sum(v >= 4 for v in q1),
            "missing": len(seen) - len(q1),
            "ratings": Counter(q1),
        }
    if len(by_participant) >= 2:
        # Repeated ratings by the same student are not independent.
        rng = random.Random(42)
        clusters = list(by_participant.values())
        rates = []
        for _ in range(2000):
            draw = rng.choices(clusters, k=len(clusters))
            rates.append(100 * sum(map(sum, draw)) / sum(map(len, draw)))
        rates.sort()
        detail["survey"]["participant_bootstrap_95"] = [rates[49], rates[1949]]
    return {"metrics": result, "counts": counts, "details": detail}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cases", type=Path)
    p.add_argument("--survey", type=Path)
    p.add_argument("--run", required=True)
    p.add_argument("--real-responses", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.survey and not args.real_responses:
        p.error(
            "Only reviewed, actual, consenting participant responses may be imported."
        )
    cases = rows(args.cases)
    verify_cases(cases)
    result = score(cases, rows(args.survey) if args.survey else [])
    result.update(run=args.run, cases_sha256=digest(args.cases.read_bytes()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        p.error("Use a new output for each frozen evaluation.")
    write(args.output, result)
