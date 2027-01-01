"""Train, freeze and evaluate intent or category transformer heads offline."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch.nn.functional import cross_entropy

from .evaluate import classifier_score
from .fetch_models import checksum
from .local import Encoder, batch, features
from .pipeline import write
from .pretrained import checked_records


class Classifier:
    def __init__(self, path):
        self.config = json.loads((path / "neural.json").read_text())
        self.classes = self.config["classes"]
        self.vocab = self.config["vocab"]
        weights = path / "head.safetensors"
        if self.config["sha256"] != checksum(weights):
            raise ValueError("Classifier fingerprint mismatch")
        self.network = Encoder(len(self.vocab), len(self.classes))
        self.network.load_state_dict(load_file(weights))
        self.network.eval()

    @torch.inference_mode()
    def predict(self, questions):
        results = []
        for start in range(0, len(questions), 8):
            ids = batch(self.vocab, [features(q) for q in questions[start : start + 8]])
            probs = self.network(ids)[1].softmax(-1)
            results.extend(
                (self.classes[int(row.argmax())], float(row.max())) for row in probs
            )
        return results


def run(directory, target, epochs=8, final=False):
    meta, records = checked_records(directory)
    seed = meta["seed"]
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    rng = random.Random(seed)
    out = directory / ("transformer-" + target)

    def split(role):
        return [
            r for r in records if r["split"] == role and r["reviewed"] and r[target]
        ]

    if final:
        path = out / "test.json"
        if path.exists():
            raise ValueError("Final results already exist")
        head = Classifier(out)
        if (
            head.config["dataset"] != meta["processed_sha256"]
            or head.config["target"] != target
        ):
            raise ValueError("Prediction target or dataset changed")
        test = split("test")
        if not test:
            raise ValueError("Missing reviewed test rows")
        results = head.predict([x["question"] for x in test])
        pred, prob = zip(*results)
        report = classifier_score([x[target] for x in test], pred, prob, target)
        report.update(
            run=f"transformer-{target}-{head.config['sha256'][:10]}",
            cases_sha256=meta["processed_sha256"],
        )
        write(path, report)
        return report
    train, valid = split("train"), split("validation")
    labels = sorted({x[target] for x in train})
    if not valid or len(labels) < 2 or epochs <= 0:
        raise ValueError(
            "Need reviewed validation rows, two training labels and positive epochs."
        )
    out.mkdir(exist_ok=False)
    counts = Counter(t for r in train for t in features(r["question"]))
    vocab = ["<pad>", "<unk>", *[k for k, _ in counts.most_common(32000)]]
    model = Encoder(len(vocab), len(labels))
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    best = -1
    for epoch in range(epochs):
        model.train()
        rng.shuffle(train)
        for start in range(0, len(train), 8):
            data = train[start : start + 8]
            x = batch(vocab, [features(r["question"]) for r in data])
            y = torch.tensor([labels.index(r[target]) for r in data])
            opt.zero_grad()
            loss = cross_entropy(model(x)[1], y)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.inference_mode():
            pred = []
            for start in range(0, len(valid), 8):
                x = batch(
                    vocab, [features(r["question"]) for r in valid[start : start + 8]]
                )
                pred.extend(labels[i] for i in model(x)[1].argmax(1).tolist())
        result = classifier_score([r[target] for r in valid], pred, target=target)
        f1 = result["metrics"][
            "f1-score" if target == "category" else "intent_f1-score"
        ]
        if f1 > best:
            best = f1
            weights = out / "head.safetensors"
            save_file(model.state_dict(), weights)
            write(out / "validation.json", result)
            write(
                out / "neural.json",
                {
                    "classes": labels,
                    "target": target,
                    "vocab": vocab,
                    "seed": seed,
                    "epoch": epoch + 1,
                    "dataset": meta["processed_sha256"],
                    "sha256": checksum(weights),
                    "torch": torch.__version__,
                },
            )
    return {"validation_macro_f1": best}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("target", choices=["category", "intent"])
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--final", action="store_true")
    print(run(**vars(p.parse_args())))
