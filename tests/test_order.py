"""The training-order experiment: teacher labels, batch orders, and runs on a toy model."""

import mlflow
import pandas as pd
import pytest
from test_camembert import SETTINGS, TEXTS, WORDS, toy_model, toy_tokenizer

from geneva_permits import camembert, order

ORDER = {"batch_size": 4, "passes": 2}  # O: 10 rows, 3 batches a pass; P: 5 rows, 2 batches
P = pd.DataFrame(
    {
        "record_key": [f"p{i}" for i in range(6)],
        "text": WORDS[:6],
        "label": ["VIL", "REN", "NOU", "EQU", "PI", "AGR"],
    }
)
RUN_SETTINGS = SETTINGS | {
    "passes": 1,
    "validation_points": 2,
    "p_excluded_classes": ["AFF"],
    "conditions": ["o_only", "p_then_o"],
}


def batches(condition, seed=13):
    order_ = order.batch_order(condition, 10, 5, ORDER, seed)
    return [(source, tuple(rows)) for source, rows in order_]


def sources(condition):
    return [source for source, _ in batches(condition)]


def test_load_p_keeps_one_accepted_label_per_description(tmp_path):
    path = tmp_path / "pool.json"
    pd.DataFrame(
        {
            "record_key": ["k1", "k2", "k3", "k4", "k5", "k6"],
            "description": ["a", "a", "b", "c", "d", "e"],
            "category": ["REN", "REN", "AFF", "UNDETERMINED", None, "PI"],
        }
    ).to_json(path, orient="records")
    p = order.load_p(["AFF"], path)
    assert p.to_dict(orient="list") == {
        "record_key": ["k1", "k6"],
        "text": ["a", "e"],
        "label": ["REN", "PI"],
    }


@pytest.mark.parametrize("condition", ["p_then_o", "o_then_p"])
def test_combined_conditions_share_their_batches(condition):
    assert len(batches(condition)) == 2 * (3 + 2)
    assert sorted(batches(condition)) == sorted(batches("mixed"))


def test_sequential_conditions_run_one_source_after_the_other():
    assert sources("p_then_o") == ["p"] * 4 + ["o"] * 6
    assert sources("o_then_p") == ["o"] * 6 + ["p"] * 4


def test_mixed_interleaves_within_each_pass():
    mixed = sources("mixed")
    assert sorted(mixed[:5]) == sorted(mixed[5:]) == ["o"] * 3 + ["p"] * 2


def test_original_only_runs_as_many_updates_from_the_same_original_batches():
    alone = batches("o_only")
    assert len(alone) == len(batches("mixed"))
    assert {source for source, _ in alone} == {"o"}
    assert alone[:6] == batches("o_then_p")[:6]


def test_the_seed_decides_the_batches():
    assert batches("mixed", 13) == batches("mixed", 13)
    assert batches("mixed", 13) != batches("mixed", 42)


def test_an_unknown_condition_raises():
    with pytest.raises(ValueError, match="unknown condition"):
        batches("p_only")


@pytest.fixture
def toy(monkeypatch, mlruns):
    monkeypatch.setattr(camembert, "load_tokenizer", lambda _settings: toy_tokenizer())
    monkeypatch.setattr(camembert, "load_model", toy_model)


def test_runs_log_their_validation_and_resume(toy):
    results = order.run_order(TEXTS, P, RUN_SETTINGS)
    assert list(results["condition"]) == ["o_only", "p_then_o"]
    assert results["macro_f1"].between(0, 1).all()
    stored = order.runs(order.EXPERIMENT)
    assert set(stored["params.updates"]) == {"5"}  # 3 batches of O and 2 of P, in both orders
    history = mlflow.MlflowClient().get_metric_history(stored["run_id"][0], "val_macro_f1")
    assert len(history) == 2
    again = order.run_order(TEXTS, P, RUN_SETTINGS)
    assert len(order.runs(order.EXPERIMENT)) == 2
    pd.testing.assert_frame_equal(results, again, check_dtype=False)
