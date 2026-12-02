# Geneva building-permit classification

Pilot project (released on `main`) and its SwissText research extension (branch
`research-extension`). For the research extension, read `documentation/RESEARCH_STATUS.md` for the
current status and next steps, and `documentation/SWISSTEXT_RESEARCH_SCOPE_v2.md` for the fixed
design.

- The test partitions (`test_recent`, `test_historical`) are used only by the pre-registered single
  evaluation. The LLM teacher in `teacher/` is frozen.
- Commits are authored by Dino Smuc alone, with no co-author lines and short plain messages. Never
  push without being asked, and ask before spending API credit.
- Keep code short and clean: short docstrings, few comments.
- Before a commit: `uv run ruff format --check .`, `uv run ruff check .`, `uv run pytest -q`.
