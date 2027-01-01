"""Explicit research import of Persian Bonyad Vokala. Keep all source text private."""

from pathlib import Path

from .fetch_models import checksum, download_ranges

REPO = "Marykka/Bonyad_Vokala_Legal_QA_Dataset"
REV = "656cb3170a57c500a3c421f8dcb29f52ee492763"
SHA = "c42fb7c2d12b0051b6241c45b7ec6cea7b6a916356e19e357cd827be3e250824"
SIZE = 194897625
NAME = "QA_from_bonyad_vokala.json"
SOURCE = Path("data/bonyad") / NAME


def fetch():
    SOURCE.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if SOURCE.exists():
        if checksum(SOURCE) != SHA:
            raise ValueError("Source fingerprint mismatch")
        return
    part = SOURCE.with_suffix(".part")
    download_ranges(
        f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{NAME}",
        part,
        "dataset",
        SIZE,
        SHA,
    )
    part.chmod(0o600)
    part.replace(SOURCE)


import argparse
import json
import platform
import random
import re
import zlib
from collections import Counter, defaultdict

import numpy as np

from .pipeline import write
from .text import normalize

RUN = Path("artifacts/bonyad-v1")
SEED = 42
PII = re.compile(
    r"@|https?://|www\.|(?:\d[ \-()]*){9,}|کد ملی|شماره تماس|شماره موبایل|شماره شناسنامه|شماره پرونده|آدرس منزل|نام خانوادگی|اینجانب\s+\S+\s+\S+"
)


def key(text):
    return " ".join(re.findall(r"\w+", re.sub(r"\d+", "0", normalize(text))))


def blocks(text):
    # Candidate generation only. Eight bands of four minhashes over word trigrams.
    words = text.split()
    if len(words) < 8:
        return
    grams = np.array(
        [
            zlib.crc32(" ".join(words[i : i + 3]).encode())
            for i in range(len(words) - 2)
        ],
        dtype=np.uint64,
    )
    signature = ((grams[:, None] * MULT + SHIFT) % 4294967291).min(axis=0)
    for band in range(8):
        yield (band, signature[4 * band : 4 * band + 4].tobytes())


rng = np.random.default_rng(SEED)
MULT, SHIFT = rng.integers(1, 4294967291, size=(2, 32), dtype=np.uint64)


def cluster(items):
    parent = list(range(len(items)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i, j):
        a, b = find(i), find(j)
        parent[max(a, b)] = min(a, b)

    seen = {}
    buckets = defaultdict(list)

    def grams(i):
        w = items[i]["key"].split()
        return set(zip(w, w[1:], w[2:]))

    for i, item in enumerate(items):
        for field in ("key", "id", "title"):
            k = item[field]
            if field == "title" and len(k.split()) < 5:
                continue
            if k:
                join(i, seen.setdefault((field, k), i))
        candidates = set()
        for block in blocks(item["key"]):
            candidates.update(buckets[block])
            buckets[block].append(i)
        if candidates:
            g = grams(i)
            for other in candidates:
                if find(other) == find(i):
                    continue
                h = grams(other)
                if len(g & h) >= 0.75 * len(g | h):
                    join(i, other)
    for i, x in enumerate(items):
        x["group_id"] = str(items[find(i)]["id"])


def prepare_source(raw, out):
    items = []
    missing = Counter()
    rejects = []
    for row in raw:
        q = (row["question"] or "").strip()
        answers = [
            a.strip()
            for a in (row["lawer_answ"] or [])
            if isinstance(a, str) and a.strip()
        ]
        label = (row["category"] or "").strip()
        for field, ok in {
            "question": q,
            "answer": answers,
            "category": label,
            "sub_category": row["sub_category"],
            "title": row["title"],
        }.items():
            if not ok:
                missing[field] += 1
        reason = None
        if not q or not label or not answers:
            reason = "missing_text"
        elif PII.search(normalize(q)) or PII.search(normalize(answers[0])):
            reason = "privacy_review"
        elif not re.search("[آ-ی]", q) or not re.search("[آ-ی]", answers[0]):
            reason = "non_persian"
        if reason:
            rejects.append({"id": row["ID"], "reason": reason})
            continue
        # Use no generated answer, title, subcategory or label as a classifier feature.
        items.append(
            {
                "id": row["ID"],
                "question": q,
                "key": key(q),
                "title": key(row["title"] or ""),
                "answer": answers[0],
                "category": label,
                "language": "fa",
                "jurisdiction": "IR",
                "reviewed": False,
                "source_split": "train",
            }
        )
    cluster(items)
    by_key = defaultdict(list)
    for x in items:
        by_key[normalize(x["question"])].append(x)
    keep = []
    for copies in by_key.values():
        conflict = (
            len({r["category"] for r in copies}) > 1
            or len({normalize(r["answer"]) for r in copies}) > 1
        )
        for j, r in enumerate(copies):
            if conflict or j:
                rejects.append(
                    {"id": r["id"], "reason": "conflict" if conflict else "duplicate"}
                )
            else:
                del r["title"], r["key"]
                keep.append(r)
    groups = defaultdict(list)
    for row in keep:
        groups[row["group_id"]].append(row)
    strata = defaultdict(list)
    for group, records in groups.items():
        label = Counter(x["category"] for x in records).most_common(1)[0][0]
        strata[label].append(group)
    randomizer = random.Random(SEED)
    for group_ids in strata.values():
        group_ids.sort()
        randomizer.shuffle(group_ids)
        n = round(len(group_ids) * 0.1)
        for idx, g in enumerate(group_ids):
            role = "test" if idx < n else "validation" if idx < 2 * n else "train"
            for x in groups[g]:
                x["split"] = role
    assert len(keep) + len(rejects) == len(raw)
    assert all(len({x["split"] for x in rs}) == 1 for rs in groups.values())
    out.mkdir(parents=True, exist_ok=False)
    path = out / "records.jsonl"
    with path.open("w") as f:
        for row in keep:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "source": REPO,
        "revision": REV,
        "sha256": SHA,
        "processed_sha256": checksum(path),
        "pipeline_sha256": checksum(Path(__file__)),
        "python": platform.python_version(),
        "seed": SEED,
        "total": len(raw),
        "retained": len(keep),
        "groups": len(groups),
        "reviewed": 0,
        "missing": missing,
        "languages": {"fa": len(keep)},
        "splits": Counter(x["split"] for x in keep),
        "quarantine": Counter(r["reason"] for r in rejects),
        "categories": Counter(x["category"] for x in keep),
        "group_overlap": 0,
    }
    write(out / "quarantine.json", rejects)
    write(out / "manifest.json", manifest)
    return manifest


def prepare():
    if checksum(SOURCE) != SHA:
        raise ValueError("Unknown snapshot")
    raw = json.loads(SOURCE.read_text())
    if (
        len(raw) != 36685
        or len({x["ID"] for x in raw}) != len(raw)
        or len({x["category"] for x in raw}) != 13
    ):
        raise ValueError("Unexpected shape or identifiers")
    print(prepare_source(raw, RUN))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["fetch", "prepare"])
    args = parser.parse_args()
    if args.action == "fetch":
        fetch()
    else:
        prepare()
