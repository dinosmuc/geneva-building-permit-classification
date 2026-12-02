# SwissText research scope

## 1. Research objective

The study investigates how the order of original administrative labels and LLM-generated labels affects classification of French Geneva building-permit descriptions. It extends the pilot project using the same description-only input, eight-category classification task and CamemBERTav2-base (`almanach/camembertav2-base`).

The central question is whether training first on LLM-labelled descriptions and then on original-labelled descriptions produces different results from mixing the two sources or reversing their order. Improvement is an empirical possibility, not an assumption.

## 2. Relationship to the pilot project

The research shares the pilot project's source data, category definitions, text preparation, dossier grouping, training implementation and evaluation framework. Its additional scope consists of LLM annotation, label-quality assessment, controlled training-order comparisons and analysis on the reserved recent test.

The pilot project's trained model is a previous experimental result. The research conditions start from a common pretrained CamemBERTav2 checkpoint, allowing their training histories to be compared from the same starting point.

## 3. Original and LLM-labelled data

Dataset O contains the original administrative labels of the training partition: all 30,782 records filed through 2010, with 20,538 distinct descriptions, exactly as used in the pilot project. Repeated descriptions stay in O, because each repetition is a separate administrative decision.

Dataset P contains existing unlabelled descriptions that receive an accepted category from an LLM teacher. Its candidate pool holds 58,482 records filed during 2014–2026, with 31,952 distinct descriptions. These are real descriptions rather than generated text.

The teacher is Claude Sonnet 5.5 (`claude-sonnet-5-5`, effort medium), prompted with `teacher/prompt.md` and called through `teacher/classify.py` (SHA-256 `e99716ee…` and `b08e8b9d…`). It reads one description at a time, together with the register's official definitions of the eight categories, and answers with one of them, or with UNDETERMINED when it is not sure of any. Ambiguous, insufficiently informative and out-of-scope descriptions, AM-type operations included, therefore receive no label rather than being forced into a category. The prompt adds one register-practice rule, derived from the training partition only (`notebooks/05_teacher_installations.ipynb`): an application that only installs solar panels, a heat pump or geothermal probes on a private property is filed as PI. The model's sampling cannot be fixed, and repeated pilot runs gave identical answers for 92–98% of descriptions, so P comes from one frozen run.

The prompt was developed on a stratified pilot of 730 validation records (100 per category, all 30 AFF) through five prompt versions and one comparison with Claude Opus 5.5; all versions are reported. On the 2,064 validation records never used in development, the frozen teacher labels 57% of the records, and 79% of those labels (95% interval 76–82%) agree with the administrative labels. AFF is the exception: only 22% of the teacher's AFF labels on validation are AFF, most of the others being REN. On the pool, the teacher assigns a category to 38,092 of the 58,482 records.

The acceptance policy follows from these validation results and was fixed before any training. P keeps the teacher's labels for seven categories and excludes UNDETERMINED and AFF, so AFF is learned from O only. P holds each distinct description once, because a repeated description carries the teacher's single answer rather than an independent decision. P therefore contains 14,747 descriptions, about half the size of O.

Teacher identity, prompt version and acceptance policy define the annotation procedure. A random sample of 200 accepted pool labels is reviewed by the author, who assigns a category before seeing the teacher's label; it measures label quality on the 2014–2026 descriptions. The original administrative annotations are imperfect references, and the earlier AI-assisted qualitative review is distinct from independent human assessment.

## 4. Training arrangements

| Condition | Arrangement | Purpose in the comparison |
|---|---|---|
| Original only | Original-labelled batches throughout | Reference without LLM labels |
| Mixed | Original-labelled and LLM-labelled batches interleaved at random | Combined supervision without separate stages |
| LLM then original | All LLM-labelled batches, then all original-labelled batches | Effect of finishing with administrative labels |
| Original then LLM | All original-labelled batches, then all LLM-labelled batches | Effect of the reverse order |
| LLM then original, restarted | As LLM then original, with a new optimizer and learning-rate schedule for the original-labelled stage | Whether the effect of the order depends on one schedule spanning both stages |
| Original then LLM, restarted | As original then LLM, with a new optimizer and learning-rate schedule for the LLM-labelled stage | The reverse order under the same restart |

Every batch holds 32 examples from a single source. The combined conditions see O and P three times each: 3 × 962 original-labelled and 3 × 461 LLM-labelled batches, 4,269 updates in all. For a given seed they use the same batches, so the order of the batches is the only difference between them; mixed training interleaves them at random, at about two original-labelled batches per LLM-labelled one. The original-only condition runs the same 4,269 updates over O alone, about 4.4 passes.

All conditions use the pilot project's settings without retuning: learning rate 3·10⁻⁵, AdamW with betas (0.9, 0.999), epsilon 10⁻⁶, weight decay 0.01 and gradient clipping at 1.0, fp16 precision, a 128-token input limit and no class weighting. One learning-rate schedule spans the whole run, with warm-up over the first 10% of the updates and a linear decay to zero, so the second stage of a sequential condition is learned at a lower learning rate; this is part of what the order manipulates.

The restarted conditions separate the order from the schedule. Each uses the same batches in the same order as its sequential counterpart, but each stage has its own AdamW state and its own schedule, with warm-up over the first 10% of the stage's updates and a linear decay to zero, so its second stage begins like an ordinary fine-tuning run. LLM-then-original restarted was added after the validation scores of the first 12 runs had been seen, original-then-LLM restarted after those of the first 15, both before any test record was scored; validation selected nothing in that decision.

The training length is fixed in advance rather than set by early stopping, so that every condition receives the same number of updates and the sequential conditions always complete both stages. Three passes lie within the epochs at which the pilot project's runs peaked (1, 3 and 5). The model after the final update is evaluated; validation scores are logged at ten evenly spaced points during training for monitoring only and select nothing.

Seeds 13, 42 and 73 give 18 main runs across the six conditions. The primary contrast is LLM-then-original versus mixed training; the other conditions provide the surrounding comparison.

## 5. Evaluation population and time setting

The reserved recent test contains 6,671 labelled records from 2014–2026, with partial coverage of 2026. Its separation accounts for related dossiers, repeated normalized descriptions and known development exposure: no test record shares a dossier or a normalized description with the training partition, the validation partition or the unlabelled pool. Validation supports development; the recent test provides the final research evaluation and is scored once, after all 18 runs. The historical test has already served the pilot project and is a secondary diagnostic here.

The main setting is retrospective completion. LLM-labelled and test descriptions cover overlapping periods, and some training descriptions can postdate individual test descriptions. The study therefore concerns classification from a later data snapshot rather than a historical forecast.

A complementary filing-date analysis restricts the LLM-labelled descriptions to filings through 2020 and evaluates test filings from 2021 onward. It uses the same frozen teacher labels and separates the filing periods without establishing historical availability of labels or pretrained models.

## 6. Metrics and analysis

Macro-F1 on the recent test is the primary outcome. Per-category precision, recall, F1 and support show whether aggregate differences hide gains or losses in smaller classes. Repeated-seed results describe training variability. Differences between conditions are estimated with a paired bootstrap that resamples test dossiers (2,000 resamples, 95% percentile intervals), scoring every condition on the same resamples and averaging its three seeds within each resample. The primary contrast is LLM-then-original versus mixed training. The secondary contrasts compare each combined condition with original-only training, LLM-then-original with original-then-LLM, each restarted condition with its sequential counterpart, and the two restarted conditions with each other. The same single evaluation scores the historical test as a secondary diagnostic.

Analysis across filing periods, sources, dossier types and description characteristics provides context for the results. Annotation coverage, the teacher's validation agreement and the human-review findings describe the additional supervision introduced by P.

## 7. Contribution and limits

The contribution is empirical evidence about training-order effects in a real administrative NLP application. Positive, negative and inconclusive effects all contribute to the answer.

Original and LLM-labelled examples differ in time, source and content as well as annotation method. Consequently, the study concerns the ordering of these particular supervision sources rather than a pure causal effect of label noise. The recent labelled test is also selective, so its scores do not establish accuracy across the entire unlabelled population. The teacher's quality is measured on 2011–2012 descriptions, and its register-practice rule on 1996–2010 practice; heat pumps, which appear in 3,625 pool descriptions but only 72 training records, may follow a practice after 2014 that cannot be checked without the test labels. The fixed training length is chosen from the pilot project rather than tuned per condition.

The research outcome comprises the controlled comparison, annotation-quality evidence and reproducible experimental artifacts. Its scope is the Geneva classification study and its extension of the pilot implementation.
