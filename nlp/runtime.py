"""Local engines. Model output never controls sources, URLs or policy actions."""

import os
import re
from functools import lru_cache
from pathlib import Path

from .text import normalize


@lru_cache(maxsize=1)
def engine():
    mode = os.getenv("DADBAN_ENGINE", "lexical")
    if mode == "lexical":
        return None
    if mode == "compact":
        from .local import ROOT, Compact

        return Compact(Path(os.getenv("DADBAN_COMPACT", str(ROOT))))
    if mode == "pretrained":
        from .pretrained import Pretrained

        return Pretrained(Path(os.getenv("DADBAN_MODELS", "artifacts/models")))
    raise ValueError(f"Unknown engine {mode}")


def verified(generated, answer):
    # Permit the full retrieved text, optionally with its one known source marker.
    # No partial sentence, changed negation/number or new legal text is allowed.
    candidate = re.sub(r"\s*\[S1\]\s*$", "", generated.strip())
    return candidate == answer


def rank_passages(question, lexical, model):
    if model is None:
        return lexical.argmax().item(), {}
    scores, label, probability = model.rank(normalize(question))
    # Rank fusion bounds the effect of high uncalibrated embedding similarities.
    # Keep a lexical floor in the policy layer.
    hybrid = [
        0.6 * float(base) + 0.4 * max(0.0, cos)
        for base, cos in zip(lexical, scores, strict=True)
    ]
    best = max(range(len(hybrid)), key=hybrid.__getitem__)
    return best, {
        "prediction": label,
        "probability": probability,
        "similarity": scores[best],
    }


@lru_cache(maxsize=2)
def learned_head(target):
    folder = os.getenv("DADBAN_" + target.upper() + "_HEAD")
    if not folder:
        return None
    from .neural import Classifier

    head = Classifier(Path(folder))
    if head.config["target"] != target:
        raise ValueError("Incorrect head target")
    return head
