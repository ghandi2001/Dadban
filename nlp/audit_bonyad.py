"""Post-run integrity diagnostics only. Never retrain or select models on this audit."""

from collections import Counter
from itertools import combinations

from .benchmark import load_data
from .bonyad import RUN, key
from .text import normalize


def audit(parts):
    questions = {s: {key(r["question"]) for r in rs} for s, rs in parts.items()}
    overlaps = {
        f"{s}/{t}": len(questions[s] & questions[t])
        for s, t in combinations(questions, 2)
    }
    if any(overlaps.values()):
        raise ValueError("Repeated question key across splits")
    training_answers = {normalize(r["answer"]) for r in parts["train"]}
    return {
        "shared_question_keys": overlaps,
        "test_references_matching_training_answers": sum(
            normalize(r["answer"]) in training_answers for r in parts["test"]
        ),
        "test_support": dict(Counter(r["category"] for r in parts["test"])),
    }


if __name__ == "__main__":
    print(audit(load_data(RUN)[1]))
