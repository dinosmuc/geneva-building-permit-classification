"""Leak checks on the teacher: no test record reaches it, it is sent the description alone, it is
the frozen one, and its labels (P) share no record, description or dossier with evaluation data."""

import hashlib
import importlib.util
from types import SimpleNamespace

import pandas as pd

from geneva_permits import order
from geneva_permits.config import PROJECT_ROOT, TEACHER_DIR
from geneva_permits.splits import EVALUATION, POOL, SPLITS_PATH, VALIDATION

SPLITS = pd.read_csv(SPLITS_PATH, dtype="string").set_index("record_key")["partition"]
FROZEN = {  # research scope, section 3
    "teacher/prompt.md": "e99716eedb345d06b7f2ad5a9dac15cd399a9a93f500d2b55e9ce2ba4df7266e",
    "teacher/classify.py": "b08e8b9d654a2ba2146d6591a187f1e27529b2bd306cedbb36a0954ad2fa9dc4",
}


def load_classify():
    path = PROJECT_ROOT / "teacher" / "classify.py"
    spec = importlib.util.spec_from_file_location("teacher_classify", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_teacher_is_the_frozen_one():
    for name, sha256 in FROZEN.items():
        content = (PROJECT_ROOT / name).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(content).hexdigest() == sha256, name


def test_the_teacher_saw_no_test_record():
    for name in ["pilot.csv", "validation.csv", "pool.csv"]:
        keys = pd.read_csv(TEACHER_DIR / name, dtype="string")["record_key"]
        assert SPLITS.reindex(keys).isin([VALIDATION, POOL]).all(), name


def test_the_pool_input_carries_no_label():
    columns = pd.read_csv(TEACHER_DIR / "pool.csv", nrows=0).columns
    assert list(columns) == ["record_key", "description"]


def test_the_teacher_is_sent_the_description_and_nothing_else():
    classify = load_classify()
    sent = {}

    def parse(**request):
        sent.update(request)
        usage = SimpleNamespace(**dict.fromkeys(classify.USAGE, 1))
        return SimpleNamespace(parsed_output=SimpleNamespace(category="PI"), usage=usage)

    client = SimpleNamespace(messages=SimpleNamespace(parse=parse))
    assert classify.classify(client, "pose d'un cabanon")["category"] == "PI"
    assert sent["messages"] == [{"role": "user", "content": "pose d'un cabanon"}]
    assert sent["system"][0]["text"] == classify.SYSTEM
    assert set(sent) == {
        "model",
        "max_tokens",
        "system",
        "messages",
        "output_config",
        "output_format",
    }


def test_p_comes_from_the_unlabelled_pool_only():
    p = order.load_p(["AFF"])
    assert SPLITS.reindex(p["record_key"]).eq(POOL).all()
    assert not p["label"].isin(["AFF", "UNDETERMINED"]).any()
    assert p["text"].is_unique


def test_p_shares_no_description_or_dossier_with_validation_or_test(records):
    keyed = records.set_index("record_key")
    evaluation = keyed.loc[SPLITS.index[SPLITS.isin(EVALUATION)]]
    p = keyed.loc[order.load_p(["AFF"])["record_key"]]
    assert not set(p["text_key"]) & set(evaluation["text_key"])
    assert not set(p["base_dossier"]) & set(evaluation["base_dossier"])
