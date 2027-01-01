# دادبان | Dadban

A local Persian legal information prototype. E5 ranks five Persian summaries of Canadian public sources, and a LoRA-tuned Qwen reproduces the selected summary. The verifier discards changed wording or new claims. The separate research dashboard runs a Persian topic classifier trained on [Bonyad Vokala](https://huggingface.co/datasets/Marykka/Bonyad_Vokala_Legal_QA_Dataset). Forum answers never serve as live legal authority. The assignment's exact LegalQA dataset remains unconfirmed.

[Persian report from the running app](http://127.0.0.1:8010/api/v1/report) · [Experiment and limitations](docs/research.md) · [Model guide](docs/models.md)

## Run locally

After setup, run `./run.sh` from the project root to rebuild and serve the UI and API together at [127.0.0.1:8010](http://127.0.0.1:8010). Stop it with Ctrl+C before starting a second copy. For a fresh machine use Python 3.13 and Node 26 with npm.

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements-ml.txt
npm --prefix frontend ci
umask 077
.venv/bin/python -m nlp.fetch_models encoder
.venv/bin/python -m nlp.fetch_models generator
.venv/bin/python -m nlp.bonyad fetch
.venv/bin/python -m nlp.bonyad prepare
.venv/bin/python -m nlp.benchmark
.venv/bin/python -m nlp.audit_bonyad
HF_HUB_OFFLINE=1 .venv/bin/python -m nlp.pretrained --faq artifacts/faq-lora --epochs 2
HF_HUB_OFFLINE=1 .venv/bin/python -m nlp.pretrained --faq artifacts/faq-lora-6 --epochs 6
./run.sh
```

Only use the preparation and training commands on a fresh installation. Existing experiments are protected against overwrite. The fetch commands explicitly request the pinned models and dataset. Startup does not download them. Use a private machine and keep all of data/ and artifacts/ local. The 2-epoch checkpoint is only needed for replay comparisons.

For live frontend editing, run `npm --prefix frontend run dev` alongside the API. The Vite proxy routes /api to the loopback server. The built app uses hash routes. Open [chat](http://127.0.0.1:8010/#/chat) or [evaluation](http://127.0.0.1:8010/#/evaluation).

1. Select the contract suggestion. The app asks which country's law applies.
2. Choose کانادا to see a summary with a link to Justice Canada. Try ایران in a new conversation to check the scope limitation.
3. Choose settings to disable temporary history or clear the session. Reloading clears all conversations. Avoid entering sensitive details. The current turn and pending clarification travel to the local API. The server does not write chat transcripts.
4. Open [data management](http://127.0.0.1:8010/#/datasets) to inspect preprocessing and try Persian topic classification. The dashboard presents the frozen research metrics and leaves the human measures unscored.

## Repository map

- `AGENTS.md` records the work agreement, phased requirements and initial scope.
- `frontend/src` contains the React RTL interface, local Vazirmatn font imports and shadcn components.
- `backend/main.py` exposes health, overview and chat. API documentation is at /docs.
- `nlp/chat.py` routes questions by rule, asks for jurisdiction, ranks evidence with character TF-IDF and returns a stored answer only for matching topic patterns. The similarity cutoff is a provisional heuristic, not calibrated confidence. Country detection uses a limited vocabulary. Follow-up context tracks topic, country and a pending question only.
- `nlp/sources.py` maintains independent Persian summaries and citations. Verify them before any deployment using [Justice Canada on civil and criminal cases](https://www.justice.gc.ca/eng/csj-sjc/just/08.html), [Justice Canada on divorce](https://www.justice.gc.ca/eng/fl-df/divorce/app.html) and [CIPO on trademarks](https://ised-isde.canada.ca/site/canadian-intellectual-property-office/en/trademarks/trademarks-guide).
- `nlp/pipeline.py` prepares local data and trains separate intent or primary category classifiers. These offline models do not automatically replace the chat rules.
- `nlp/experiment.py` runs the single-turn chat baseline or exports an offline prompt for eligible questions. The experiment uses the selected local engine. The export only writes prompts and never sends them to another service.
- `nlp/evaluate.py` scores frozen predictions and produces a shareable aggregate. [Research protocol](docs/research.md) and [Persian survey](docs/survey-fa.md) describe the study.

## Neural chat and research

The launcher prefers the verified pretrained pair and six-epoch FAQ adapter. It uses Apple MPS for Qwen where available, otherwise CPU. Force CPU with `DADBAN_DEVICE=cpu ./run.sh`. Use `DADBAN_ADAPTER='' ./run.sh` to test the base model. The compact fallback can be built with `.venv/bin/python -m nlp.local` and selected with `DADBAN_ENGINE=compact ./run.sh`. Without either pair or compact checkpoint, the launcher uses lexical retrieval. `DADBAN_RESEARCH=0 ./run.sh` disables automatic loading of the Bonyad experiment. The research endpoint accepts a single question and returns a tentative topic and probability or nulls. Its heuristic 0.60 display threshold does not filter the benchmark.

[Training and evaluation guide](docs/models.md) covers the compact architecture, optional pretrained models, reviewed assignment intake, label training, grounded generation and held-out comparisons. The dashboard's reports page offers a Persian Markdown report, aggregate JSON when available, and the blank student survey. Only benchmark results from configured files populate acceptance cards.

## Alternative workflow for an assignment-specific dataset

The [LegalQA paper](https://arxiv.org/html/2409.07713v1) points to [jonathanli/law_qa_eval](https://huggingface.co/datasets/jonathanli/law_qa_eval). This candidate is unconfirmed. The paper describes 323 evaluation cases, while [repository metadata](https://huggingface.co/api/datasets/jonathanli/law_qa_eval) lists 323 train and 229 test rows at revision 656e9f51c0969197d86c3a0fd053fa7e50c5f5d1. Its license is undeclared. Confirm the assignment ID, rights, source roles and category annotations first. No command below downloads a dataset.

Keep a private, immutable source snapshot. Use UTF-8 JSONL, CSV or Parquet with input/output or question/answer. Preserve original split names in a split column when combining files. Supply string IDs in id, group_id, case_id and translation_of. Use reviewed=true with human-checked category and intent labels only. Store language, jurisdiction, source permissions and review notes with the private snapshot. No geographic flair is treated as a legal topic.

```sh
source .venv/bin/activate
python -m nlp.pipeline prepare data/approved.jsonl artifacts/run01 --source "$SOURCE_ID" --revision "$REVISION" --approved-for-use
python -m nlp.pipeline train artifacts/run01 category
python -m nlp.pipeline train artifacts/run01 intent
```

1. Set SOURCE_ID and REVISION to the confirmed immutable source identifiers. Audit personal information manually. The built-in patterns only catch obvious emails and long number sequences.
2. Inspect manifest.json and quarantine.json. Missing questions or answers, conflicting answers, privacy flags and exact repeats are held out. Normalization maps Persian character variants and digits for matching. The source snapshot remains authoritative.
3. Groups join exact questions, supplied links and close character matches. Pairwise comparison is quadratic and intended for small academic samples. Manually group semantic paraphrases and translations. Existing test membership outranks development membership. Unsplit data targets 80/10/10 by group. With train/test and no validation, reserve about 20% of training groups for validation. Inspect actual counts and label balance before fitting.
4. The training command verifies the processed fingerprint. It learns character n-gram weights from training questions only. Balanced logistic regression then estimates class boundaries from reviewed labels. The saved pipeline includes the vocabulary. Only validation rows enter the development report. Inspect rare-class recall before selecting a model. Never load untrusted serialized models.
5. Keep test examples isolated. Record the chosen code version and dependency locks with each run. A new preparation run requires a new output directory.

## Run an evaluation

Use a distinct, de-identified single-turn cases file. For the current chat use `export DADBAN_ENGINE=pretrained DADBAN_ADAPTER=artifacts/faq-lora-6 DADBAN_DEVICE=auto HF_HUB_OFFLINE=1`. For smaller baselines use `export DADBAN_ENGINE=compact` or `export DADBAN_ENGINE=lexical`. Each JSONL record needs a unique string case_id and a question. Optional fields are expected_category, expected_action, expected_source_urls (a list) and reference. Include a reviewed Persian reference only on answerable cases. Use auto classification. Never include the starter questions in a generalization benchmark.

```sh
source .venv/bin/activate
python -m nlp.experiment data/cases.jsonl data/predictions.jsonl
python -m nlp.experiment data/cases.jsonl data/prompts.jsonl --prompts
python -m nlp.evaluate data/predictions.jsonl --run baseline-01 --output artifacts/baseline-01.json
```

For expert review add a numeric expert_score of 0, 1 or 2 to each answerable prediction in a separate reviewed copy. Include only actual survey results with `--survey data/ratings.csv --real-responses` and choose a fresh output path. The case and evaluation commands reject normalized matches to starter questions, duplicate prompts and references copied directly from the built-in passages. Review translations, semantic paraphrases and leakage from other data by hand. Do not point the web server at participant records or raw predictions. Restart using only the desired aggregate files. Both settings are optional.

```sh
DADBAN_MANIFEST=artifacts/run01/manifest.json DADBAN_EVALUATION=artifacts/baseline-01.json ./run.sh
```

## Verification

```sh
DADBAN_INSTALLED_TESTS=1 DADBAN_ML_TESTS=1 HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -q
npm --prefix frontend run build
# With the local server running and Google Chrome installed
node frontend/tests/smoke.mjs
```

The browser test creates disposable local sessions and writes screenshots to /tmp. The test suite uses isolated fixtures and never exports academic results. No participant responses are simulated.

## Score a frozen classifier

Use this once the development model, labels and split have been reviewed. The category and intent experiments are independent. Each requires reviewed examples in training, validation and test. Check quarantine counts before approving a run. Rejected protected rows still reserve related groups. Group overlap measures known links and text matches only. Inspect paraphrases manually.

```sh
source .venv/bin/activate
python -m nlp.pipeline test artifacts/run01 category --final
python -m nlp.pipeline test artifacts/run01 intent --final
DADBAN_MANIFEST=artifacts/run01/manifest.json DADBAN_EVALUATION=artifacts/run01/category.test.json ./run.sh
```

Training freezes the processed data hash, pipeline code, target, classes, library versions and seed in a model manifest. Final scoring checks this manifest, deterministically fits the same training recipe from the local data, and scores only the protected partition. This avoids deserializing a model file. Each target produces one test JSON per directory. The command refuses to overwrite a frozen run. Repeated comparisons on a held-out test set can still bias model selection. Use validation for all decisions.

Select one evaluation report at a time. Only category accuracy feeds the category target. Intent accuracy has its own row. The UI shows per-class metrics, error pairs, confidence bins and a Wilson interval when available. Trustworthy application of the interval requires independent examples. Top-label ECE is the sample-weighted absolute gap between confidence and observed accuracy over ten fixed bins, in percentage points. Lower is better. It measures classifier calibration, not evidence quality. Linked cases may require a group bootstrap instead. The survey is available as [a blank Persian download](http://127.0.0.1:8010/api/v1/survey). No response collection endpoint exists.

The server checks manifest and report schemas. Invalid configured files produce a generic HTTP 503. Set the environment variables only to approved aggregates and inspect source names, run labels and class labels for identifying information before use. To start without reports, unset both variables and use DADBAN_RESEARCH=0. The dashboard never needs a joblib file, case-by-case records or a survey CSV.
