"""Explicit opt-in acquisition of public model files only. No dataset or Hub client."""

import argparse
import json
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
from pathlib import Path

MODELS = {
    "encoder": (
        "intfloat/multilingual-e5-small",
        "614241f622f53c4eeff9890bdc4f31cfecc418b3",
        "mit",
        ["special_tokens_map.json", "sentencepiece.bpe.model"],
    ),
    "generator": (
        "Qwen/Qwen2.5-0.5B-Instruct",
        "7ae557604adf67be50417f59c2c2f167def9a775",
        "apache-2.0",
        ["generation_config.json", "merges.txt", "vocab.json", "LICENSE"],
    ),
}


# x-linked-size and x-linked-etag at the immutable Hub revisions above.
WEIGHTS = {
    "encoder": (
        470641600,
        "1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477",
    ),
    "generator": (
        988097824,
        "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
    ),
}


def resume_weights(url, temp, role):
    return download_ranges(url, temp, role, *WEIGHTS[role])


def download_ranges(url, temp, role, total, expected):
    start = temp.stat().st_size if temp.exists() else 0
    if start == total and checksum(temp) == expected:
        return
    cache = temp.parent / ".ranges"
    cache.mkdir(exist_ok=True)
    step = 8 * 1024 * 1024
    for attempt in range(2):

        def chunk(i):
            stop = min(i + step, total)
            path = cache / f"{i}-{stop}"
            if path.exists() and path.stat().st_size == stop - i:
                return path
            partial = path.with_suffix(".tmp")
            for retry in range(8):
                offset = partial.stat().st_size if partial.exists() else 0
                if offset >= stop - i:
                    offset = 0
                cmd = [
                    "curl",
                    "-fsSL",
                    "--http1.1",
                    "--proto",
                    "=https",
                    "--connect-timeout",
                    "18",
                    "--max-time",
                    "240",
                    "--speed-limit",
                    "8192",
                    "--speed-time",
                    "30",
                    "--max-filesize",
                    str(stop - i - offset),
                    "-r",
                    f"{i + offset}-{stop - 1}",
                    "-D",
                    "-",
                    "-o",
                    "-",
                    url,
                ]
                # Separate headers from payload so a server ignoring Range cannot corrupt the assembly.
                tail = path.with_suffix(".tail")
                cmd[-2] = str(tail)
                r = subprocess.run(cmd, capture_output=True, check=False)
                if tail.exists() and re.search(
                    rf"(?im)^content-range: bytes {i + offset}-{stop - 1}/{total}\s*$",
                    r.stdout.decode(errors="replace"),
                ):
                    with (
                        partial.open("ab" if offset else "wb") as dest,
                        tail.open("rb") as src,
                    ):
                        shutil.copyfileobj(src, dest)
                    tail.unlink()
                    if partial.stat().st_size == stop - i:
                        partial.replace(path)
                        print(role, "verified range", i, stop, flush=True)
                        return path
                print(
                    role,
                    i,
                    "retry",
                    retry,
                    r.returncode,
                    r.stderr.decode()[:100],
                    flush=True,
                )
                time.sleep(min(20, 2**retry))
            raise RuntimeError(f"Could not fetch byte range {i}-{stop - 1}")

        with ThreadPoolExecutor(max_workers=6) as pool:
            parts = list(pool.map(chunk, range(start, total, step)))
        joined = temp.with_suffix(".assembled")
        with joined.open("wb") as dest:
            for path in ([temp] if start else []) + parts:
                with path.open("rb") as src:
                    shutil.copyfileobj(src, dest, 1024 * 1024)
        if checksum(joined) == expected:
            joined.replace(temp)
            for part in parts:
                part.unlink()
            return
        # A failed digest invalidates all newly assembled ranges. Do not
        # keep reusing bad cached bytes across retries or later invocations.
        for part in parts:
            part.unlink()
        joined.unlink()
        start = 0
    raise ValueError("Weight checksum mismatch")


def checksum(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def acquire(role, root):
    repo, revision, license_id, extra = MODELS[role]
    dest = root / role
    dest.mkdir(parents=True, exist_ok=True)
    metadata = dest / "snapshot.json"
    files = [
        "model.safetensors",
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "README.md",
        *extra,
    ]

    def get(name):
        out = dest / name
        if out.exists():
            sha = checksum(out)
            if name == "model.safetensors" and sha != WEIGHTS[role][1]:
                raise ValueError("Unexpected local model weights")
            return sha
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
        temp = out.with_suffix(out.suffix + ".part")
        if name == "model.safetensors":
            resume_weights(url, temp, role)
            temp.replace(out)
            return checksum(out)
        headers = subprocess.check_output(
            [
                "curl",
                "--http1.1",
                "--continue-at",
                "-",
                "--proto",
                "=https",
                "-fsSL",
                "--retry",
                "3",
                "--connect-timeout",
                "20",
                "--speed-limit",
                "1024",
                "--speed-time",
                "120",
                "-D",
                "-",
                "-o",
                str(temp),
                url,
            ]
        ).decode(errors="replace")
        sha = checksum(temp)
        etag = re.search(r'(?im)^x-linked-etag:\s*"?([a-f0-9]{64})', headers)
        if etag and etag[1] != sha:
            raise ValueError(f"Digest mismatch on {name}")
        if name.endswith(".json"):
            json.loads(temp.read_text())
        temp.replace(out)
        print(role, name, flush=True)
        return sha

    with ThreadPoolExecutor(max_workers=4) as pool:
        hashes = dict(zip(files, pool.map(get, files)))
    snapshot = {
        "repo": repo,
        "revision": revision,
        "license": license_id,
        "sha256": hashes,
    }
    if metadata.exists() and snapshot != json.loads(metadata.read_text()):
        raise ValueError("Snapshot changed")
    metadata.write_text(json.dumps(snapshot, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("role", choices=list(MODELS))
    parser.add_argument("--root", type=Path, default=Path("artifacts/models"))
    options = parser.parse_args()
    acquire(options.role, options.root)
