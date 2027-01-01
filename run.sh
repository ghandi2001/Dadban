#!/bin/sh
set -eu
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1
if [ -z "${DADBAN_ENGINE:-}" ]; then
    root="${DADBAN_MODELS:-artifacts/models}"
    if [ -f "$root/encoder/snapshot.json" ] && [ -f "$root/generator/snapshot.json" ]; then
        export DADBAN_ENGINE=pretrained
    elif [ -f artifacts/compact/config.json ]; then
        export DADBAN_ENGINE=compact
    fi
fi
if [ "${DADBAN_ENGINE:-}" = pretrained ]; then
    export DADBAN_DEVICE="${DADBAN_DEVICE:-auto}"
    if [ -z "${DADBAN_ADAPTER+x}" ] && [ -f artifacts/faq-lora-6/training.json ]; then
        export DADBAN_ADAPTER=artifacts/faq-lora-6
    fi
fi
run=artifacts/bonyad-v1
if [ "${DADBAN_RESEARCH:-1}" = 1 ] && [ -z "${DADBAN_MANIFEST:-}" ] && [ -z "${DADBAN_EVALUATION:-}" ] && [ -f "$run/manifest.json" ]; then
    export DADBAN_MANIFEST="$run/manifest.json"
    if [ -f "$run/evaluation.json" ]; then
        export DADBAN_EVALUATION="$run/evaluation.json"
        export DADBAN_TOPIC_MODEL="$run/classifier"
    fi
fi
npm --prefix frontend run build
exec .venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8010 --no-access-log
