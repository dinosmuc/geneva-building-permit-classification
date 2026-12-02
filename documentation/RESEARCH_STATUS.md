# Research extension: status and next steps

Handoff for continuing the SwissText research extension on branch `research-extension`, written on
2 December 2026. The design is fixed in `documentation/SWISSTEXT_RESEARCH_SCOPE_v2.md`; read it first.

## Done

| Step | Where |
|---|---|
| LLM teacher developed on a 730-record validation pilot and frozen | `teacher/`, scope section 3 |
| Register-practice rule for solar panels, heat pumps and geothermal probes, from training years only | `notebooks/05_teacher_installations.ipynb` |
| All 2,794 validation records labelled by the teacher, to measure it | `data/teacher/validation.json` |
| All 58,482 pool records labelled; P = 14,747 distinct descriptions (no AFF, no UNDETERMINED) | `data/teacher/pool.json`, `order.load_p` |
| Training-order experiment: 4 conditions × 3 seeds, 4,269 updates each, final model | `src/geneva_permits/order.py`, `permits train order` |
| Leak checks and a real CamemBERT check | `tests/test_leakage.py`, `tests/test_order.py` |

Teacher quality on the 2,064 validation records never used in development: 57% of records labelled,
79% of those labels agree with the register (95% interval 76–82%). About $24 of the $100 API credit
is spent; no further API calls are planned.

## Next steps

1. **Set up the GPU machine** (NVIDIA RTX 2070):

   ```sh
   git switch research-extension
   uv sync
   uv run permits data fetch
   uv run permits data preprocess
   ```

2. **Check the real model on the GPU.** Both checks must pass; the second prints the speed and an
   estimate for the full experiment:

   ```sh
   uv run pytest --real-bert -s tests/test_order.py -k real_bert
   ```

3. **Run the experiment**: 12 runs, about 8–12 minutes each on the RTX 2070, 1.5–2.5 hours in
   total. A rerun of the command skips finished runs, so an interruption loses at most one run.

   ```sh
   uv run permits train order
   ```

   Progress: `uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db`, experiment `order`.
   The validation scores it prints are for monitoring only; they select nothing.

4. **Write the single test evaluation before anyone looks at the test.** Not built yet. It scores the
   final model of every run once on `test_recent` (6,671 records), as scope sections 5 and 6
   specify: macro-F1 as primary outcome, per-class scores, and a paired bootstrap over test dossiers
   (2,000 resamples, 95% percentile intervals) with each condition's three seeds averaged within
   each resample. The primary contrast is `p_then_o` against `mixed`. Reuse
   `evaluate.bootstrap` and follow `holdout.run_test` (refuse a dirty tree, refuse a second scoring).
   Commit it, then run it once.

5. **Human review of 200 pool labels** (scope section 3): a random sample of accepted P labels, which
   the author labels before seeing the teacher's category. Prepare a spreadsheet; the author does
   the review.

The complementary filing-date analysis of scope section 5 (P through 2020, test from 2021) needs its
own runs and comes after the main results.

## Rules for continuing

- **The test partitions stay untouched** until the single evaluation of step 4. Nothing reads them
  to choose settings, and the teacher never saw them (`tests/test_leakage.py`).
- **The teacher is frozen.** Do not edit `teacher/prompt.md` or `teacher/classify.py` and do not
  relabel; a test checks their SHA-256.
- **Settings change only before results exist,** and only after the change is written into the scope
  document. `config.yaml` (`training`, `research`) holds the fixed design.
- **Report everything that was tried,** including the teacher's prompt versions.

## Working with the author

- Commits are authored by Dino Smuc alone: no co-author lines, short plain messages.
- Never push without being asked. Ask before anything that costs API credit.
- Keep code short and clean, in the style of `src/geneva_permits`: short docstrings, few comments.
- Before a commit: `uv run ruff format --check .`, `uv run ruff check .`, `uv run pytest -q`.

## If the GPU check fails

`torch.cuda.is_available()` is `False` when the installed PyTorch is the CPU build, which is what
PyPI serves on Windows. Install the CUDA build of the same PyTorch version from the PyTorch index
(pytorch.org, "Get Started"). If `uv run` then reinstalls the CPU build from the lock file, run the
commands with `uv run --no-sync`.
