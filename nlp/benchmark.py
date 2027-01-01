"""Frozen Bonyad experiment. Never expose a forum answer to the live chat."""

import json
from pathlib import Path

import numpy as np
import sklearn
from scipy.optimize import minimize_scalar
from scipy.sparse import hstack
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, log_loss
from sklearn.preprocessing import normalize as unit
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from .bonyad import REPO, REV, RUN, SEED, SHA
from .evaluate import classifier_score, score
from .fetch_models import checksum
from .pipeline import digest, rows, write
from .text import normalize

NAME = "بنیاد وکلا · دسته‌بندی پرسش و بازیابی نزدیک‌ترین پاسخ آموزشی · نسخهٔ ۱"


def features(kind, vocab=None):
    word = kind == "word"
    return TfidfVectorizer(
        analyzer=kind,
        ngram_range=(1, 2) if word else (3, 5),
        min_df=2 if word else 3,
        max_features=80000 if word else 100000,
        sublinear_tf=True,
        vocabulary=vocab,
        dtype=np.float32,
    )


def design(words, chars):
    return unit(hstack([words, chars], format="csr"))


def load_data(directory):
    meta = json.loads((directory / "manifest.json").read_text())
    source = directory / "records.jsonl"
    if (
        meta["source"],
        meta["revision"],
        meta["sha256"],
        meta["seed"],
        meta["group_overlap"],
    ) != (REPO, REV, SHA, SEED, 0) or checksum(source) != meta["processed_sha256"]:
        raise ValueError("Unexpected benchmark snapshot")
    groups = {}
    parts = {s: [] for s in ("train", "validation", "test")}
    for r in rows(source):
        split = r["split"]
        if groups.setdefault(r["group_id"], split) != split:
            raise ValueError("Group leakage")
        parts[split].append(r)
    if {k: len(v) for k, v in parts.items()} != meta["splits"]:
        raise ValueError("Unexpected split sizes")
    return meta, parts


class TopicModel:
    """Load only JSON and numeric arrays. No pickle deserialization."""

    def __init__(self, directory):
        meta = json.loads((directory / "fit.json").read_text())
        for file in ("weights.npz", "vocabulary.json"):
            if checksum(directory / file) != meta[file]:
                raise ValueError("Changed topic model")
        vocab = json.loads((directory / "vocabulary.json").read_text())
        self.word = features("word", vocab["word"])
        self.char = features("char_wb", vocab["char"])
        with np.load(directory / "weights.npz", allow_pickle=False) as a:
            self.word.idf_ = a["word_idf"]
            self.char.idf_ = a["char_idf"]
            self.labels = a["labels"]
            self.coef = a["coef"]
            self.bias = a["bias"]
            self.temperature = float(a["temperature"])

    def predict(self, questions):
        texts = [normalize(q) for q in questions]
        words = self.word.transform(texts)
        x = design(words, self.char.transform(texts))
        probs = softmax((x @ self.coef.T + self.bias) / self.temperature, axis=1)
        return (
            self.labels[probs.argmax(axis=1)].tolist(),
            probs.max(axis=1).tolist(),
            words,
            x.getnnz(axis=1),
        )


def retrieval(train, test, index, queries):
    # Full test set, training-only word TF-IDF index. No label filtering.
    for start in range(0, len(test), 64):
        sim = (queries[start : start + 64] @ index.T).toarray()
        for row, s in zip(test[start : start + 64], sim, strict=True):
            answer = train[int(s.argmax())]["answer"] if s.max() > 0 else ""
            yield {
                "case_id": str(row["id"]),
                "answer": answer,
                "reference": row["answer"],
            }


@threadpool_limits.wrap(limits=2)
def run(directory=RUN):
    from backend.aggregates import Evaluation

    meta, parts = load_data(directory)
    train, val, test = (parts[s] for s in ("train", "validation", "test"))

    def questions(rs):
        return [normalize(r["question"]) for r in rs]

    def labels(rs):
        return [r["category"] for r in rs]

    out = directory / "classifier"
    if not out.exists():
        word, char = features("word"), features("char_wb")
        qt, qv = questions(train), questions(val)
        print("Fitting vectorizers", flush=True)
        x = design(word.fit_transform(qt), char.fit_transform(qt))
        xv = design(word.transform(qv), char.transform(qv))
        y, yv = labels(train), labels(val)
        candidates = []
        for c in (1.0, 4.0):
            clf = LinearSVC(C=c, random_state=SEED, dual=True, max_iter=3000).fit(x, y)
            f1 = float(f1_score(yv, clf.predict(xv), average="macro"))
            print("Validation macro F1", c, f1, flush=True)
            candidates.append((f1, clf))
        _, best = max(candidates, key=lambda pair: pair[0])
        scores = best.decision_function(xv)
        temperature = minimize_scalar(
            lambda t: log_loss(yv, softmax(scores / t, axis=1), labels=best.classes_),
            bounds=(0.05, 5),
            method="bounded",
        ).x
        out.mkdir(mode=0o700)
        write(
            out / "vocabulary.json",
            {
                k: {s: int(v) for s, v in model.vocabulary_.items()}
                for k, model in (("word", word), ("char", char))
            },
        )
        np.savez_compressed(
            out / "weights.npz",
            word_idf=word.idf_,
            char_idf=char.idf_,
            labels=best.classes_.astype(str),
            coef=best.coef_,
            bias=best.intercept_,
            temperature=temperature,
        )
        write(
            out / "fit.json",
            {
                "dataset": meta["processed_sha256"],
                "seed": SEED,
                "C": best.C,
                "temperature": temperature,
                "validation_f1": {str(m.C): f for f, m in candidates},
                "weights.npz": checksum(out / "weights.npz"),
                "vocabulary.json": checksum(out / "vocabulary.json"),
                "code": checksum(Path(__file__)),
            },
        )
    fit = json.loads((out / "fit.json").read_text())
    result = directory / "evaluation.json"
    if (
        fit["dataset"] != meta["processed_sha256"]
        or result.exists()
        or fit["code"] != checksum(Path(__file__))
    ):
        raise ValueError(
            "Use a fresh run for a changed or already evaluated experiment"
        )
    model = TopicModel(out)
    pred, conf, queries, _ = model.predict(questions(test))
    result_data = classifier_score(labels(test), pred, conf)
    print("Scoring frozen nearest-neighbor baseline", flush=True)
    cases = list(
        retrieval(train, test, model.word.transform(questions(train)), queries)
    )
    qa = score(cases)
    for k in qa:
        result_data[k].update(qa[k])
    result_data.update(
        run=NAME,
        cases_sha256=digest(json.dumps(cases, sort_keys=True).encode()),
        model={
            "target": "category",
            "dataset": fit["dataset"],
            "seed": SEED,
            "classes": model.labels.tolist(),
            "training_count": len(train),
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
            "code_sha256": fit["code"],
        },
    )
    Evaluation.model_validate(result_data)
    write(result, result_data)
    print(result_data["metrics"])


if __name__ == "__main__":
    run()
