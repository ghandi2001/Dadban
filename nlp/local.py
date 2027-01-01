"""CPU reference model for the built-in source index, independent of LegalQA.

Jointly learn a topic head and a dense retriever. Pretrain a small causal decoder
on the source paragraphs, then fine-tune it to answer with retrieved evidence.
Never score generalization on the five entries used to build the model.
"""

import argparse
import json
import re
from dataclasses import asdict
from pathlib import Path
from threading import Lock

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from .pipeline import digest, write
from .sources import ENTRIES
from .text import normalize, tokens

ROOT = Path("artifacts/compact")
LIMIT = 384
VERSION = "fa-grounded-1"


def corpus_id():
    return digest(json.dumps([asdict(e) for e in ENTRIES], sort_keys=True).encode())


def features(text):
    result = []
    for word in tokens(text):
        if not word.isalnum():
            continue
        result.append(word)
        w = "^" + word + "$"
        result.extend("#" + w[i : i + 3] for i in range(len(w) - 2))
    return result[:LIMIT]


def pieces(text):
    # Retain exact spacing, Persian half-spaces, punctuation and numbers.
    return re.findall(r"\S+\s*", text)


def batch(vocab, seqs):
    index = {s: i for i, s in enumerate(vocab)}
    tensors = [
        torch.tensor([index.get(t, 1) for t in (s or ["<unk>"])], dtype=torch.long)
        for s in seqs
    ]
    return nn.utils.rnn.pad_sequence(tensors, batch_first=True, padding_value=0)


def transformer(dim):
    layer = nn.TransformerEncoderLayer(
        dim, 4, dim * 2, dropout=0, batch_first=True, activation="gelu"
    )
    return nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)


class Encoder(nn.Module):
    def __init__(self, n, classes):
        super().__init__()
        self.words = nn.Embedding(n, 48, padding_idx=0)
        self.network = transformer(48)
        self.output = nn.Linear(48, classes)

    def forward(self, ids):
        mask = ids.eq(0)
        x = self.network(self.words(ids), src_key_padding_mask=mask)
        pooled = x.masked_fill(mask.unsqueeze(-1), 0).sum(1) / (~mask).sum(
            1, keepdim=True
        )
        return F.normalize(pooled), self.output(pooled)


class Decoder(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.words = nn.Embedding(n, 64, padding_idx=0)
        self.pos = nn.Embedding(LIMIT, 64)
        self.network = transformer(64)
        self.output = nn.Linear(64, n)

    def forward(self, ids):
        n = ids.size(1)
        x = self.words(ids) + self.pos(torch.arange(n))
        mask = torch.ones(n, n, dtype=torch.bool).triu(1)
        return self.output(self.network(x, mask=mask, is_causal=True))


def prefix(question, evidence):
    return [
        "<q>",
        *pieces(normalize(question))[:72],
        "<source>",
        *pieces(evidence),
        "<fa>",
    ]


def fit_lm(model, vocab, examples, steps):
    seq = [a + b + ["<end>"] for a, b in examples]
    ids = batch(vocab, seq)
    targets = ids[:, 1:].clone()
    for i, (prompt, _) in enumerate(examples):
        targets[i, : len(prompt) - 1] = -100
    targets[targets == 0] = -100
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    for _ in range(steps):
        opt.zero_grad()
        out = model(ids[:, :-1])
        loss = F.cross_entropy(out.flatten(0, 1), targets.flatten())
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return float(loss.detach())


def train(out=ROOT, steps=80, seed=42):
    if steps < 1:
        raise ValueError("Positive step count required")
    if out.exists():
        raise FileExistsError("Use a fresh output directory")
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    qs = [features(e.question) for e in ENTRIES]
    docs = [features(e.keywords + " " + e.answer) for e in ENTRIES]
    cats = sorted({e.category for e in ENTRIES})
    labels = torch.tensor([cats.index(e.category) for e in ENTRIES])
    vocab = ["<pad>", "<unk>", *sorted({word for row in qs + docs for word in row})]
    enc = Encoder(len(vocab), len(cats))
    pairs = batch(vocab, qs + docs)
    opt = torch.optim.AdamW(enc.parameters(), lr=0.002)
    for _ in range(steps):
        opt.zero_grad()
        vectors, logits = enc(pairs)
        q, d = vectors.chunk(2)
        loss = F.cross_entropy(logits, labels.repeat(2)) + F.cross_entropy(
            q @ d.T / 0.08, torch.arange(len(q))
        )
        loss.backward()
        opt.step()
    tune = [(prefix(e.question, e.answer), pieces(e.answer)) for e in ENTRIES]
    lexicon = [
        "<pad>",
        "<unk>",
        "<end>",
        "<q>",
        "<source>",
        "<fa>",
        *sorted({t for a, b in tune for t in a + b if not t.startswith("<")}),
    ]
    lm = Decoder(len(lexicon))
    base_loss = fit_lm(lm, lexicon, [(["<source>"], b) for _, b in tune], steps)
    tuned_loss = fit_lm(lm, lexicon, tune, steps)
    out.mkdir(parents=True)
    save_file(enc.state_dict(), out / "encoder.safetensors")
    save_file(lm.state_dict(), out / "decoder.safetensors")
    write(
        out / "config.json",
        {
            "version": VERSION,
            "vocab": vocab,
            "lexicon": lexicon,
            "categories": cats,
            "corpus": corpus_id(),
            "source_count": len(ENTRIES),
            "seed": seed,
            "steps_per_stage": steps,
            "torch": torch.__version__,
            "training_loss": {
                "encoder": float(loss.detach()),
                "pretrain": base_loss,
                "fine_tune": tuned_loss,
            },
        },
    )
    print(
        f"Fitted compact source model on {len(ENTRIES)} entries. No held-out evaluation."
    )


class Compact:
    name = "compact"

    def __init__(self, root=ROOT):
        cfg = json.loads((root / "config.json").read_text())
        if cfg["version"] != VERSION or cfg["corpus"] != corpus_id():
            raise ValueError("Retrain the compact model for this corpus")
        torch.set_num_threads(2)
        self.lock = Lock()
        self.training = {
            k: cfg[k]
            for k in (
                "version",
                "seed",
                "steps_per_stage",
                "source_count",
                "training_loss",
                "corpus",
            )
        }
        self.vocab = cfg["vocab"]
        self.lexicon = cfg["lexicon"]
        self.labels = cfg["categories"]
        self.encoder = Encoder(len(self.vocab), len(self.labels))
        self.decoder = Decoder(len(self.lexicon))
        for key in ["encoder", "decoder"]:
            module = getattr(self, key)
            module.load_state_dict(load_file(root / f"{key}.safetensors"))
            module.eval()
        with torch.inference_mode():
            self.documents = self.encoder(
                batch(
                    self.vocab, [features(e.keywords + " " + e.answer) for e in ENTRIES]
                )
            )[0]

    @torch.inference_mode()
    def rank(self, text):
        with self.lock:
            query, logits = self.encoder(batch(self.vocab, [features(text)]))
            scores = (query @ self.documents.T)[0]
            probs = logits.softmax(-1)[0]
            return scores.tolist(), self.labels[int(probs.argmax())], float(probs.max())

    @torch.inference_mode()
    def generate(self, question, entry):
        # Generate freely, then let the shared evidence verifier decide whether
        # the answer can be shown. The decoder never supplies its own citations.
        with self.lock:
            ids = batch(self.lexicon, [prefix(question, entry.answer)])
            output = []
            for _ in range(min(LIMIT - ids.size(1), len(pieces(entry.answer)) + 12)):
                next_id = self.decoder(ids)[0, -1].argmax().view(1, 1)
                if next_id.item() == 2:
                    break
                output.append(self.lexicon[next_id.item()])
                ids = torch.cat((ids, next_id), dim=1)
            return "".join(output).strip()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT)
    p.add_argument("--steps", type=int, default=80)
    args = p.parse_args()
    train(args.out, args.steps)
