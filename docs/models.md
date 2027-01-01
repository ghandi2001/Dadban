# Local training and scientific scope

## Current deployment

The current launcher loads the pinned [E5](https://huggingface.co/intfloat/multilingual-e5-small) encoder and [Qwen](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) generator locally. The latter uses the six-epoch FAQ adapter when present. See the [reproduction commands](../README.md) and [independent topic experiment](research.md). The research model and Canadian response policy use different category systems.

### FAQ copy training

1. The five public Persian summaries in nlp/sources.py supply all five training targets. The prompt and supporting summary go into Qwen's chat template. The target is the exact summary followed by the source marker and end token. Masking the prompt limits the loss to target tokens.
2. Freeze the backbone. Train rank-4 query and value updates with AdamW at 0.0001, clipping the gradient norm to 1. Use seed 42, batch size one and full sequences. Reject inputs over 1,024 tokens. Save the prompt, losses, base revision, data and adapter hashes.
3. Compare the base generator with the two- and six-epoch adapters using the five FAQ prompts. Record exact matches separately from responses supplied by the fallback. An optional source marker is accepted. Replaying training prompts tests copying only. Independent legal validation requires separate cases and expert review.
4. The full pretrained pair costs about 1.46 GB in weights. The small adapter uses about 1 MB of storage. Local runs have no billed inference API requests. The Mac uses float16 MPS generation by default in the launcher and CPU retrieval. Standalone Python defaults to CPU. Device and dependency versions can change exact generations.

## Compact fallback


The working demonstration uses the five existing educational question and source pairs. Only the matching system and source reproduction can be exercised with these examples. No academic benchmark, independent legal review or participant feedback is inferred from reproducing them.

1. `nlp/local.py` normalizes Persian word forms and produces word and character trigram features. A two-layer, four-head attention encoder produces 48-dimensional unit vectors. A classifier learns the existing five topic keys. A contrastive objective encourages the paired question and document vectors to match. One entry per topic makes overfitting likely.
2. The causal decoder uses two transformer layers, a 64-dimensional representation, a triangular attention mask and next-token cross-entropy. First it fits the summaries, then it learns to reproduce them when conditioned on the question and retrieved passage. The second stage masks prompt tokens in the loss. This is intentionally a small copy-grounding experiment. It does not teach general law.
3. `nlp/runtime.py` combines lexical and dense similarities with provisional weights 0.6 and 0.4. The selected topic, jurisdiction, minimum lexical support and question pattern must also agree. Classification confidence is uncalibrated. The model cannot authorize a topic or assign a jurisdiction. No externally supplied reference is trusted.
4. Greedy generation is local. The verifier accepts only the entire retrieved summary with an optional S1 marker. An unmatched answer is discarded. The interface shows the source summary and explains the fallback. The source URL comes from the curated entry. This policy restricts fabrication but cannot guarantee relevance, topical coverage or legal currency.

The output directory includes two safe tensor files and a manifest with the source fingerprint, loss values, seed, vocabulary and step count. The current model uses 80 optimization steps in each stage. The printed losses are training diagnostics only. Generate [the Persian report](http://127.0.0.1:8010/api/v1/report) locally.

## Intake when the assignment becomes available

No dataset is downloaded by these commands. Keep source material under ignored data/. The project does not have confirmed access to the assigned LegalQA corpus. Before using a local source, record the assignment, provenance, authority to use it, exact revision and resolution of held-out split roles. A filled text field is an attestation, not automatic license verification.

`nlp.intake.Approval` defines a JSON file with repository in owner/name form, revision as a full 40-character commit, assignment_reference, license_or_permission, provenance, split_decision, language, jurisdiction, question_column, answer_column and parts. Each part requires a path relative to the specification, SHA-256 digest, expected row count and train, validation, test or unsplit designation. Review sensitive material before importing. Run from the repository root with the Python environment activated.

```sh
python -m nlp.intake data/approval.json data/annotations.csv
# Authorized reviewers fill reviewed_category, intent, group_id and reviewed in the private sheet.
python -m nlp.intake data/approval.json data/annotations.csv --ingest artifacts/assignment
python -m nlp.neural artifacts/assignment/prepared category
python -m nlp.neural artifacts/assignment/prepared intent
```

The importer verifies counts, digests, column names, source roles and exact annotation coverage. Use consistent IDs when grouping related cases. The original source is unchanged. Set reviewed to true only for checked rows. An unreviewed row is excluded from fitting. Source-provided categories are preserved separately. Document label disagreements and hold out uncertain examples. Primary labels are single-valued.

The transformer classifier builds its vocabulary and class inventory from training rows alone. It uses AdamW with clipped gradients, eight-row batches, and validation macro F1 to select a checkpoint. Only after freezing choices run the protected tests once.

```sh
python -m nlp.neural artifacts/assignment/prepared category --final
python -m nlp.neural artifacts/assignment/prepared intent --final
DADBAN_CATEGORY_HEAD=artifacts/assignment/prepared/transformer-category \
DADBAN_INTENT_HEAD=artifacts/assignment/prepared/transformer-intent \
DADBAN_MANIFEST=artifacts/assignment/prepared/manifest.json \
DADBAN_EVALUATION=artifacts/assignment/prepared/transformer-category/test.json ./run.sh
```

Only enable heads whose labels and language match the interface. Learned classification is advisory. A reviewed model cannot expand the list of approved sources. Non-Persian data alone cannot demonstrate Persian quality. Compare the classical model and transformer using identical case groups, validation decisions and protected test IDs. Do not combine validation scores with final scores.

## Pretrained backend setup

This mode requires additional weights and is independent of the compact backend. The downloader retrieves only pinned public model artifacts. It never requests dataset records, customer questions or private inputs. Interrupted downloads retain .part files for resumption. It checks safetensor file length and stores file fingerprints. Local inference checks those fingerprints and never loads remote model code. Use only a trusted local artifact directory.

- [Multilingual E5 small](https://huggingface.co/intfloat/multilingual-e5-small) uses query and passage prefixes, masked mean pooling and cosine similarity. Its repository declares MIT.
- [Qwen2.5 0.5B Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) provides local greedy generation. Its repository declares Apache 2.0.

```sh
python -m nlp.fetch_models encoder
python -m nlp.fetch_models generator
DADBAN_ENGINE=pretrained ./run.sh
```

Only use the next step for training data reviewed for the intended purpose. LoRA freezes the base generator and adjusts rank-four adapters on its query and value projections using the full answer as both source evidence and the intended copied target. This checks faithful reproduction. It cannot evaluate independent factual reasoning. It excludes validation, test, unreviewed, non-Persian and non-Canadian rows. Review the adapter on validation cases before enabling it.

```sh
python -m nlp.pretrained artifacts/assignment/prepared artifacts/lora01 --epochs 1
DADBAN_ENGINE=pretrained DADBAN_ADAPTER=artifacts/lora01 ./run.sh
```

Training runs locally on CPU. The optional pretrained pair requires roughly 1.5 GB of model downloads plus several GB of runtime memory. Training cost depends on sequence length, epochs, memory and CPU throughput. Local execution uses electricity. No cloud instance is provisioned. The integration suite constructs tiny models inside isolated temporary directories and verifies adapter training, reloading and inference. These tests are not a benchmark of the downloaded models.
