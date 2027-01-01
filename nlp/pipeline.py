"""Offline, local-only ingestion and supervised baselines. See README for contracts."""

import argparse
import csv
import hashlib
import json
import platform
import random
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from importlib.metadata import version
from pathlib import Path

from .text import normalize


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def rows(path):
    if path.suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        return pq.read_table(path).to_pylist()
    # Unicode line separators can occur inside a JSON string. Only split on physical lines.
    with path.open(encoding="utf-8") as stream:
        return [json.loads(s) for s in stream if s.strip()]


def clean(value):
    return value.strip() if isinstance(value, str) else ""


def prepare(path, out, source, revision, seed=42):
    if not source.strip() or not revision.strip():
        raise ValueError("A source identifier and immutable revision are required.")
    original = rows(path)
    if not original:
        raise ValueError("Empty inputs cannot be published.")
    groups = {}

    def root(a):
        groups.setdefault(a, a)
        while groups[a] != a:
            groups[a] = groups[groups[a]]
            a = groups[a]
        return a

    def connect(a, b):
        a, b = root(a), root(b)
        groups[max(a, b)] = min(a, b)

    items = []
    rejects = []
    examples = {}
    links = []
    missing = Counter()
    split_names = {"train", "validation", "test", ""}
    for i, r in enumerate(original, 1):
        question = clean(r.get("input")) or clean(r.get("question"))
        answer = clean(r.get("output")) or clean(r.get("answer"))
        split = clean(r.get("split"))
        if split not in split_names:
            raise ValueError(f"Unrecognized split on row {i}")
        # Protect original roles even for a rejected row. Never group all blank
        # questions together. Numeric source IDs occur in many Parquet files.
        for key_name, present in [
            ("question", question),
            ("answer", answer),
            ("category", clean(r.get("category"))),
            ("intent", clean(r.get("intent"))),
            ("language", clean(r.get("language"))),
        ]:
            if not present:
                missing[key_name] += 1
        key = normalize(question)
        group = digest(key.encode()) if key else f"missing-{i}"
        root(group)
        for field in (
            "group_id",
            "case_id",
            "translation_of",
            "id",
            "annotation_group",
        ):
            identifier = r.get(field)
            if identifier is not None and str(identifier).strip():
                connect(group, digest(("case/" + str(identifier).strip()).encode()))
        links.append((group, split))
        if not key:
            rejects.append({"row": i, "reason": "missing_text"})
            continue
        # Conservative grouping, never silently delete paraphrases.
        for other, g in examples.items():
            if key != other and min(len(other), len(key)) >= 25:
                match = SequenceMatcher(None, key, other, autojunk=False)
                if match.quick_ratio() >= 0.9 and match.ratio() >= 0.9:
                    connect(group, g)
        examples[key] = group
        if not normalize(answer) or re.search(
            r"[\w.+-]+@[\w.-]+\.\w+|\d{10,}", question + " " + answer
        ):
            rejects.append(
                {
                    "row": i,
                    "reason": "missing_text"
                    if not normalize(answer)
                    else "privacy_review",
                }
            )
            continue
        items.append(
            {
                "row": i,
                "question": question,
                "answer": answer,
                "category": clean(r.get("reviewed_category"))
                or clean(r.get("category")),
                "original_category": clean(r.get("category")),
                "language": clean(r.get("language")) or "unknown",
                "jurisdiction": clean(r.get("jurisdiction")) or "unknown",
                "intent": clean(r.get("intent")),
                "reviewed": str(r.get("reviewed", "")).lower() == "true",
                "source_split": split,
                "group_id": group,
            }
        )
    for x in items:
        x["group_id"] = root(x["group_id"])
    assigned = defaultdict(set)
    answers = defaultdict(set)
    for link, role in links:
        if role:
            assigned[root(link)].add(role)
    priority = ["test", "validation", "train"]

    def protected(x):
        roles = assigned[x["group_id"]]
        return bool(roles and x["source_split"] != min(roles, key=priority.index))

    labels = defaultdict(set)
    for x in items:
        if not protected(x):
            key = normalize(x["question"])
            answers[key].add(normalize(x["answer"]))
            if x["reviewed"] and x["category"]:
                labels[key].add(x["category"])
    if any(x["source_split"] for x in items) and not all(
        x["source_split"] for x in items
    ):
        raise ValueError(
            "Mixed assigned and unassigned records. Resolve their roles before processing."
        )
    keep = []
    seen = set()
    for x in sorted(items, key=lambda row: not row["reviewed"]):
        pair = (normalize(x["question"]), normalize(x["answer"]))
        reason = None
        if protected(x):
            reason = "protected_overlap"
        elif len(answers[pair[0]]) > 1:
            reason = "conflicting_answers"
        elif len(labels[pair[0]]) > 1:
            reason = "conflicting_labels"
        elif pair in seen:
            reason = "duplicate"
        if reason:
            rejects.append({"row": x["row"], "reason": reason})
            continue
        seen.add(pair)
        keep.append(x)
    if not keep:
        raise ValueError(
            "No usable examples. Check schema, conflicts and privacy flags."
        )
    ids = sorted({x["group_id"] for x in keep if x["source_split"] in ("", "train")})
    random.Random(seed).shuffle(ids)
    supplied = {role for _, role in links}
    if supplied == {"train"}:
        raise ValueError(
            "Only training data supplied. Include protected evaluation splits or explicitly review the unsplit source."
        )
    n = len(ids)
    test_n = max(1, round(n * 0.1)) if supplied == {""} and n >= 3 else 0
    val_n = (
        max(1, round(n * (0.1 if test_n else 0.2)))
        if "validation" not in supplied and n - test_n >= 2
        else 0
    )
    tests = set(ids[:test_n])
    valid = set(ids[test_n : test_n + val_n])
    for x in keep:
        g = x["group_id"]
        x["split"] = (
            "test"
            if g in tests
            else "validation"
            if g in valid
            else x["source_split"] or "train"
        )
    counts = Counter(x["split"] for x in keep)
    splits_by_group = defaultdict(set)
    for row in keep:
        splits_by_group[row["group_id"]].add(row["split"])
    if any(len(partitions) != 1 for partitions in splits_by_group.values()):
        raise ValueError("Group leakage detected")
    stats = {
        "missing": missing,
        "languages": Counter(x["language"] for x in keep),
        "categories": Counter(
            x["category"] or "unknown" for x in keep if x["reviewed"]
        ),
        "group_overlap": 0,
        "pipeline_sha256": digest(
            Path(__file__).read_bytes()
            + Path(__file__).with_name("text.py").read_bytes()
        ),
        "python": platform.python_version(),
        "source": source,
        "revision": revision,
        "sha256": digest(path.read_bytes()),
        "seed": seed,
        "total": len(original),
        "retained": len(keep),
        "splits": counts,
        "quarantine": Counter(x["reason"] for x in rejects),
        "groups": len({x["group_id"] for x in keep}),
        "reviewed": sum(x["reviewed"] for x in keep),
    }
    out.mkdir(parents=True, exist_ok=False)
    records = out / "records.jsonl"
    records.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in keep))
    stats["processed_sha256"] = digest(records.read_bytes())
    write(out / "quarantine.json", rejects)
    write(out / "manifest.json", stats)
    return stats


def train(directory, target, final=False):
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import classification_report
    from sklearn.pipeline import make_pipeline

    path = directory / "records.jsonl"
    meta = json.loads((directory / "manifest.json").read_text())
    if meta["processed_sha256"] != digest(path.read_bytes()):
        raise ValueError("Dataset fingerprint mismatch")
    data = [x for x in rows(path) if x["reviewed"] and x[target]]
    train_rows = [x for x in data if x["split"] == "train"]
    frozen = directory / f"{target}.model.json"
    provenance = {
        "target": target,
        "dataset": meta["processed_sha256"],
        "seed": meta["seed"],
        "classes": sorted({x[target] for x in train_rows}),
        "training_count": len(train_rows),
        "sklearn": version("scikit-learn"),
        "numpy": version("numpy"),
        "code_sha256": digest(
            Path(__file__).read_bytes()
            + Path(__file__).with_name("text.py").read_bytes()
        ),
    }
    test_file = directory / f"{target}.test.json"
    if final:
        if test_file.exists():
            raise ValueError("This test report is frozen.")
        if not frozen.exists() or json.loads(frozen.read_text()) != provenance:
            raise ValueError("Train and freeze a matching development run first.")
    elif frozen.exists():
        raise ValueError("This model is frozen. Create a new experiment directory.")
    val = [x for x in data if x["split"] == "validation"]
    if len({x[target] for x in train_rows}) < 2 or not val:
        raise ValueError(
            "Need at least two reviewed training classes and reviewed validation data."
        )
    model = make_pipeline(
        TfidfVectorizer(preprocessor=normalize, analyzer="char_wb", ngram_range=(2, 5)),
        LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=meta["seed"]
        ),
    )
    model.fit([x["question"] for x in train_rows], [x[target] for x in train_rows])
    if final:
        # Deterministic refit from checked inputs avoids loading a pickle.
        from .evaluate import classifier_score

        test = [x for x in data if x["split"] == "test"]
        if not test:
            raise ValueError("No reviewed held-out cases")
        X = [x["question"] for x in test]
        result = classifier_score(
            [x[target] for x in test],
            model.predict(X).tolist(),
            model.predict_proba(X).max(axis=1).tolist(),
            target,
        )
        result.update(
            run=f"{target}-tfidf-{meta['processed_sha256'][:10]}", model=provenance
        )
        write(test_file, result)
        return result
    pred = model.predict([x["question"] for x in val])
    report = classification_report(
        [x[target] for x in val], pred, output_dict=True, zero_division=0
    )
    write(directory / f"{target}.validation.json", report)
    joblib.dump(model, directory / f"{target}.joblib")
    write(frozen, provenance)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    subs = p.add_subparsers(dest="cmd", required=True)
    prep = subs.add_parser("prepare")
    prep.add_argument("path", type=Path)
    prep.add_argument("out", type=Path)
    prep.add_argument("--source", required=True)
    prep.add_argument("--revision", required=True)
    prep.add_argument("--seed", type=int, default=42)
    prep.add_argument("--approved-for-use", action="store_true", required=True)
    fit = subs.add_parser("train")
    fit.add_argument("directory", type=Path)
    fit.add_argument("target", choices=["category", "intent"])
    test = subs.add_parser("test")
    test.add_argument("directory", type=Path)
    test.add_argument("target", choices=["category", "intent"])
    test.add_argument("--final", action="store_true", required=True)
    a = vars(p.parse_args())
    mode = a.pop("cmd")
    a.pop("approved_for_use", None)
    print(prepare(**a) if mode == "prepare" else train(**a))
