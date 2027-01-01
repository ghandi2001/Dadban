# Dadban research and report protocol

## Research question and dataset

Compare a lexical Persian baseline with compact neural and optional multilingual semantic retrieval on unseen, jurisdiction-matched questions. Resolve the exact assignment dataset and usage terms first. Record languages, collection dates, intended jurisdiction, labels, class counts and split provenance. The current application uses independent public Canadian summaries. The interface language does not establish Iranian legal coverage.

## Persian research substitute

Maryk (2025), [Bonyad Vokala Legal Q&A Dataset](https://huggingface.co/datasets/Marykka/Bonyad_Vokala_Legal_QA_Dataset), sourced from [Bonyad Vokala](https://www.bonyadvokala.com). This is a Persian legal forum corpus from Iran. The IR flag denotes source context. Individual questions may involve other jurisdictions. The card lists Apache 2.0. That declaration does not establish the consent of every contributor or the legal validity of any answer. Keep all records, derived vocabularies, checkpoints and responses private. There is no confirmed match to an assigned LegalQA repository.

The pinned revision is `656cb3170a57c500a3c421f8dcb29f52ee492763`. The SHA-256 of QA_from_bonyad_vokala.json is `c42fb7c2d12b0051b6241c45b7ec6cea7b6a916356e19e357cd827be3e250824`. Only the publisher's train split exists. The schema includes an integer ID, category, optional subcategory, title, question, lawyer replies in `lawer_answ` and a machine reply in `ai_answ`. Exclude machine replies. Use the first nonempty lawyer reply as a single noisy reference.

1. Preserve the raw snapshot and normalize Unicode, Persian characters, digits and spacing for matching. Screen questions and the selected reply for contact details and sensitive patterns. A script check is only a language proxy. No automatic filter guarantees anonymity. Quarantine flagged records, conflicting duplicates, redundant copies and missing usable answers. No question content appears in the public report.
2. Group by ID, normalized question with digit runs masked for grouping, or matching titles of at least five words. Use eight four-hash MinHash bands over word trigrams to propose near-duplicates, requiring Jaccard similarity of at least 0.75 before joining. Numbers remain available to the models. Stratify groups by majority label, seed 42. Target an 80/10/10 train, validation and test split. Record the actual counts and processed fingerprint in the local manifest.
3. Fit word uni/bigrams and character boundary 3–5 grams on training questions alone. Concatenate normalized sparse TF-IDF vectors and fit a linear support vector classifier. Select C from 1 and 4 by validation macro F1. Fit a scalar temperature by minimizing validation log loss. Save numeric arrays and vocabulary separately and check their hashes before inference. No title, category hint, answer or ID enters the features.
4. Measure all test predictions without the interactive confidence threshold. Separately retrieve the training question with maximum word TF-IDF cosine similarity, taking the first training row in a tie, and abstain on zero overlap. Compare its answer with the held-out reference using normalized Persian tokens with punctuation separated. SacreBLEU uses pre-tokenized input with tokenize=none. Its warning about separated periods is expected. Report corpus BLEU and mean ROUGE F1 on a 0–100 scale.
5. Audit normalized question keys across partitions and check whether test references also occur among training answers. Repeated short replies can inflate overlap. Grouping may miss hidden case links. Keep test data frozen.

## Additional assignment-specific preprocessing and splits

Follow the README pipeline. Report missingness, rejection reasons, retained records, duplicate groups and actual partition sizes. Keep all related cases together. Have reviewers check province, applicability and source dates. Do not tune on test questions or index held-out answers. Preserve independent Persian references. Audit repeated source passages even across independently curated material.

## Model and prompt engineering

| Method | What it tests | Compute and cost driver | Limitation |
|---|---|---|---|
| Current rules and lexical retrieval | Transparent question routing and source matching | CPU, no inference API fees | Narrow phrasing and five answer topics |
| Offline TF-IDF and logistic regression | Learned primary topic or intent | CPU, annotation effort | Needs reviewed labels |
| Multilingual transformer | Contextual intent or category recognition | GPU helpful for training, cost equals hours times rental rate | May overfit, requires Persian testing |
| Semantic search | Retrieval across paraphrases and languages | Precompute embeddings, CPU viable on small corpora | Similarity alone cannot prove jurisdiction or support |
| RAG | Answer synthesis over retrieved text | Model memory or input and output token fees | Verify each claim and citation independently |
| Adapter fine-tuning | Consistency of Persian style and abstention | GPU memory, training time and reviewed examples | Cannot supply missing legal authority |

The compact encoder and causal language decoder have run on the five application entries. The Qwen adapter was trained and exercised on the same five summaries. See [copy checks](models.md). No comparison on the assignment dataset has been run. Compare on the same held-out cases. Record model, tokenizer, memory, batch size, latency, pricing date and actual usage. The offline fa-1 prompt builder separates instructions from evidence. It emits no prompt without an eligible answer. Chat generation enforces a strict complete-text match and returns the original source summary on mismatches.

## Ambiguity and context

Test missing jurisdiction, unclear parties, conflicting topics, corrections, new topics, unsupported jurisdictions, single-turn clarity and repeated clarification. Compare expected and actual need for clarification. Separately count incorrect abstentions, unsupported answers and unnecessary follow-ups. Inspect conversation sequences manually. The batch runner evaluates single turns only.

## Evaluation methodology

- Predeclare primary label accuracy >=80% provisionally. Confirm whether the assignment instead uses end-to-end accuracy. Record numerator, denominator and interval. Use per-label support and macro precision, recall and F1. The detail report uses fractions, while dashboard scores use 0–100. For a learned classifier, compare validation reliability bins with empirical accuracy before choosing an abstention threshold.
- Use reviewed Persian references, normalized Persian characters and digits, separated half-spaces and retained punctuation. Record the [SacreBLEU signature](https://github.com/mjpost/sacrebleu). Require corpus BLEU >30 on the 0–100 scale. Report mean per-case ROUGE-1, ROUGE-2 and ROUGE-L F1. Keep empty predictions for missed answers. Word overlap does not establish legal correctness.
- Ask a qualified reviewer to score answerable cases. Give 0 for unsupported, wrong or missing answers, 1 for material omissions, and 2 for correct, applicable and supported answers. Report the fraction rated 2 only after complete scoring.
- Invite 10–15 consenting students to rate six shared, de-identified scenarios in randomized order using [the survey](survey-fa.md). Blind model identities. Keep participant codes anonymous. Agree on retention and withdrawal arrangements before recruitment. Record one CSV row per participant and case with columns participant,case_id,q1 through q8. Leave skipped items empty. Do not create placeholder ratings.
- Primary relevance is the share of valid Q1 ratings of 4 or 5. Require >70%. Report response counts, missing ratings, positive count, unique participants and distribution. The scorer resamples participants as clusters 2,000 times with seed 42 when at least two have valid Q1. Interpret small samples cautiously. Relevance does not measure legal correctness.

## Reporting actual results

Generate the [Persian report](http://127.0.0.1:8010/api/v1/report) from the running app. Keep the exported report and local `artifacts/bonyad-v1/evaluation.json` outside version control. Report the category classifier and the retrieval baseline separately. Neither measures E5/Qwen response quality in Canada. Leave expert correctness, student relevance and other unsupported measures unscored until independent evidence is available.

## Error analysis

Report the most common confusion pairs and test support for each class. Use blinded review to distinguish ambiguous labels from model errors. Avoid extrapolating scores to absent or rare topics and the separate chat menu.

Inspect de-identified failures by category, language, jurisdiction and action. Count classification, retrieval, unsupported assertion, missed clarification and citation errors separately. Include disagreement notes and document any fixes against validation cases only.

## Limitations and future work

Country detection is heuristic. The five educational summaries lack independent legal review. Confirm LegalQA and applicable rights, expand reviewed coverage, build Persian annotations, evaluate retrieval relevance and calibration, and compare optional models. Report unresolved uncertainty and any failure to meet targets.

## Reproducibility checklist

1. Confirm the assignment's dataset ID, rights and split semantics. Record the revision, source digest, code version and dependency locks.
2. Check original vs reviewed labels, group links and privacy flags. Supply category and intent as primary labels. The baseline does not yet support simultaneous multiple categories.
3. Review the baseline validation score and lock the experiment. Report the single held-out run with raw counts, per-class support and grouped error pairs. The dashboard reports an approximate Wilson interval for independent cases and confidence bins for the offline logistic classifier.
4. Calculate an independent decision metric for clarification and exact action selection. Inspect clarification recall and unnecessary clarification rates alongside overall decision accuracy. A refusal on an answerable reference receives an empty prediction in text-overlap evaluation.
5. Collect voluntary ratings only after consent and store them outside version control. The blank survey is downloadable from گزارش‌ها. Publish aggregated metrics only after review.
6. Record remaining limitations including heuristic language and jurisdiction handling, unsupported topics, annotation quality, distribution shift and uncertain estimates from small samples.
