"""Classify descriptions with the teacher model and store the categories as JSON.

    uv run python teacher/classify.py data/teacher/pilot.csv data/teacher/pilot.json
    uv run python teacher/classify.py data/teacher/pool.csv data/teacher/pool.json

The input is a CSV with a description column. The output keeps every input column and adds the
teacher's category (one of the eight, UNDETERMINED when it is not sure of any, null when the
model gave no valid answer) and the tokens its request used. Only the description is sent, and each
distinct description once; a repeated description shows the same answer and tokens. The output
is saved as the run goes and a rerun skips what it already holds, so an interrupted run carries
on where it stopped. At the end the run prints the categories, the tokens and the cost.
"""

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import anthropic
import pandas as pd
from pydantic import BaseModel, ValidationError

from geneva_permits.config import PROJECT_ROOT, load_config

TEACHER = load_config()["teacher"]
SYSTEM = (PROJECT_ROOT / TEACHER["prompt"]).read_text(encoding="utf-8")
PRICES = TEACHER["prices_usd_per_mtok"]
USAGE = list(PRICES)  # the token counts of response.usage that are billed
WORKERS = 64  # ~2,000 requests a minute: about a sixth of the account's 13,000 RPM (Scale tier)
SAVE_EVERY = 500


class Answer(BaseModel):
    category: Literal["AFF", "AGR", "AGV", "EQU", "NOU", "PI", "REN", "VIL", "UNDETERMINED"]


def load_env():
    """KEY=VALUE lines of .env, such as ANTHROPIC_API_KEY, that are not already set."""
    path = PROJECT_ROOT / ".env"
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            name, _, value = line.partition("=")
            if value.strip() and not name.startswith("#"):
                os.environ.setdefault(name.strip(), value.strip().strip("'\""))


def classify(client, description):
    """The teacher's category for one description, None when it gave no valid answer, and the
    tokens the request used."""
    try:
        response = client.messages.parse(
            model=TEACHER["model"],
            max_tokens=2000,
            # the prompt is the same in every request: cache it, so later requests read it
            # at a tenth of the input price instead of paying for it again
            system=[{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": description}],
            output_config={"effort": TEACHER["effort"]},
            output_format=Answer,
        )
    except ValidationError:  # an answer cut off by max_tokens is not valid JSON; tokens unknown
        return {"category": None}
    answer = response.parsed_output
    usage = {name: getattr(response.usage, name) or 0 for name in USAGE}
    return {"category": answer.category if answer else None} | usage


def save(records, answers, path):
    """The records answered so far, with their answer; written whole, then swapped in."""
    done = records[records["description"].isin(list(answers))]
    done = done.join(pd.DataFrame.from_dict(answers, orient="index"), on="description")
    temporary = path.with_suffix(".tmp")
    temporary.write_text(done.to_json(orient="records", force_ascii=False, indent=1), "utf-8")
    temporary.replace(path)


def main(source, target):
    records = pd.read_csv(source, dtype="string")
    target = Path(target)
    previous = json.loads(target.read_text(encoding="utf-8")) if target.is_file() else []
    fields = ["category", *USAGE]
    answers = {row["description"]: {k: row.get(k) for k in fields} for row in previous}
    todo = [text for text in records["description"].unique() if text not in answers]
    print(f"{len(records)} records, {len(todo)} descriptions to classify")

    load_env()
    client = anthropic.Anthropic(max_retries=8)
    pool = ThreadPoolExecutor(WORKERS)
    try:
        results = pool.map(lambda text: classify(client, text), todo)
        for count, (text, answer) in enumerate(zip(todo, results, strict=True), start=1):
            answers[text] = answer
            if count % SAVE_EVERY == 0:
                save(records, answers, target)
                print(f"{count} / {len(todo)}")
    finally:
        pool.shutdown(cancel_futures=True)  # on an error or Ctrl+C, send nothing more
        save(records, answers, target)

    table = pd.DataFrame(list(answers.values()))
    tokens = table.reindex(columns=USAGE).sum()
    cost = sum(tokens[name] * PRICES[name] for name in USAGE) / 1e6
    per_1000 = cost / len(answers) * 1000
    print(f"saved {target}")
    print(table["category"].value_counts(dropna=False).to_string())
    print(tokens.astype(int).to_string())
    print(f"cost ${cost:.2f} for {len(answers)} descriptions, ${per_1000:.2f} per 1,000")


if __name__ == "__main__":
    main(*sys.argv[1:])
