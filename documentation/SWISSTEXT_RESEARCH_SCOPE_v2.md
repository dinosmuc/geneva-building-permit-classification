# SwissText research scope

## 1. Research objective

The study investigates how the order of original administrative labels and LLM-generated labels affects classification of French Geneva building-permit descriptions. It extends the pilot project using the same description-only input, eight-category classification task and CamemBERTav2-base (`almanach/camembertav2-base`).

The central question is whether training first on LLM-labelled descriptions and then on original-labelled descriptions produces different results from mixing the two sources or reversing their order. Improvement is an empirical possibility, not an assumption.

## 2. Relationship to the pilot project

The research shares the pilot project's source data, category definitions, text preparation, dossier grouping, training implementation and evaluation framework. Its additional scope consists of LLM annotation, label-quality assessment, controlled training-order comparisons and analysis on the reserved recent test.

The pilot project's trained model is a previous experimental result. The research conditions start from a common pretrained CamemBERTav2 checkpoint, allowing their training histories to be compared from the same starting point.

## 3. Original and LLM-labelled data

Dataset O contains descriptions with original administrative labels from the training partition, currently 30,782 records filed through 2010. Dataset P contains existing unlabelled descriptions that receive accepted categories from an LLM teacher.

The candidate pool for P contains 58,482 records filed during 2014–2026, with 31,952 distinct descriptions. These are real descriptions rather than generated text.

The teacher is Claude Sonnet 5.5 (`claude-sonnet-5-5`, effort medium), prompted with `teacher/prompt.md` and called through `teacher/classify.py` (SHA-256 `e99716ee…` and `b08e8b9d…`). It reads one description at a time, together with the register's official definitions of the eight categories, and answers with one of them, or with UNDETERMINED when it is not sure of any. Ambiguous, insufficiently informative and out-of-scope descriptions, AM-type operations included, therefore receive no label rather than being forced into a category. The prompt adds one register-practice rule, derived from the training partition only (`notebooks/05_teacher_installations.ipynb`): an application that only installs solar panels, a heat pump or geothermal probes on a private property is filed as PI. The model's sampling cannot be fixed, and repeated pilot runs gave identical answers for 92–98% of descriptions, so P comes from one frozen run.

The prompt was developed on a stratified pilot of 730 validation records (100 per category, all 30 AFF) through five prompt versions and one comparison with Claude Opus 5.5; all versions are reported. On the 2,064 validation records never used in development, the frozen teacher labels 57% of the records, and 79% of those labels (95% interval 76–82%) agree with the administrative labels. AFF is the exception: only 22% of the teacher's AFF labels on validation are AFF, most of the others being REN.

The acceptance policy follows from these validation results and is fixed before any training. P keeps the teacher's labels for seven categories and excludes UNDETERMINED and AFF, so AFF is learned from O only. P holds each distinct description once, because a repeated description carries the teacher's single answer rather than an independent decision. P therefore contains 14,747 descriptions.

Teacher identity, prompt version and acceptance policy define the annotation procedure. A separately reviewed sample of pool labels supports assessment of label quality on the 2014–2026 descriptions. The original administrative annotations are imperfect references, and the earlier AI-assisted qualitative review is distinct from independent human assessment.

## 4. Training arrangements

| Condition | Arrangement | Purpose in the comparison |
|---|---|---|
| Original only | Original-labelled examples throughout | Reference without LLM labels |
| Mixed | Interleaved original-labelled and LLM-labelled batches | Combined supervision without separate stages |
| LLM then original | LLM-labelled batches followed by original-labelled batches | Effect of finishing with administrative labels |
| Original then LLM | Original-labelled batches followed by LLM-labelled batches | Effect of the reverse order |

The combined conditions share the same O and P examples and source-exposure counts. Their difference is the ordering of batches. Common initialization, effective batch size, optimization settings and total training budget support that comparison. The original-only condition matches the total budget through greater exposure to original-labelled examples.

The primary comparison uses fixed-budget final checkpoints. Seeds 13, 42 and 73 give 12 main runs across the four conditions. The primary contrast is LLM-then-original versus mixed training; the other conditions provide the surrounding comparison.

## 5. Evaluation population and time setting

The reserved recent test currently contains 6,671 labelled records from 2014–2026, with partial coverage of 2026. Its separation accounts for related dossiers, repeated normalized descriptions and known development exposure. Validation supports development; the recent test provides the final research evaluation. The historical test has already served the pilot project and is a secondary diagnostic here.

The main setting is retrospective completion. LLM-labelled and test descriptions cover overlapping periods, and some training descriptions can postdate individual test descriptions. The study therefore concerns classification from a later data snapshot rather than a historical forecast.

A complementary filing-date analysis restricts LLM-labelled descriptions to filings through 2020 and evaluates test filings from 2021 onward. It separates the filing periods without establishing historical availability of labels or pretrained models.

## 6. Metrics and analysis

Macro-F1 on the recent test is the primary outcome. Per-category precision, recall, F1 and support show whether aggregate differences hide gains or losses in smaller classes. Repeated-seed results describe training variability, while paired comparisons and dossier-grouped uncertainty estimates describe differences between schedules.

Analysis across filing periods, sources, dossier types and description characteristics provides context for the results. Annotation coverage and human-review findings describe the additional supervision introduced by P.

## 7. Contribution and limits

The contribution is empirical evidence about training-order effects in a real administrative NLP application. Positive, negative and inconclusive effects all contribute to the answer.

Original and LLM-labelled examples differ in time, source and content as well as annotation method. Consequently, the study concerns the ordering of these particular supervision sources rather than a pure causal effect of label noise. The recent labelled test is also selective, so its scores do not establish accuracy across the entire unlabelled population. The teacher's quality is measured on 2011–2012 descriptions, and its register-practice rule on 1996–2010 practice; heat pumps, which appear in 3,625 pool descriptions but only 72 training records, may follow a practice after 2014 that cannot be checked without the test labels.

The research outcome comprises the controlled comparison, annotation-quality evidence and reproducible experimental artifacts. Its scope is the Geneva classification study and its extension of the pilot implementation.
