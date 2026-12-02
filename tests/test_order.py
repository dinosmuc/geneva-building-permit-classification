"""The training-order experiment: teacher labels, batch orders, and runs on a toy model."""

import mlflow
import pandas as pd
import pytest
import torch
from test_camembert import SETTINGS, TEXTS, WORDS, toy_model, toy_tokenizer

from geneva_permits import camembert, order
from geneva_permits.config import load_config
from geneva_permits.preprocess import load_texts, train_validation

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


def test_training_reads_no_test_record(toy, monkeypatch):
    seen = []
    encode = camembert.encode

    def recording(tokenizer, texts, max_seq_length):
        seen.extend(texts["record_key"])
        return encode(tokenizer, texts, max_seq_length)

    monkeypatch.setattr(camembert, "encode", recording)
    tests = pd.DataFrame(
        {
            "record_key": ["t1", "t2"],
            "partition": ["test_recent", "test_historical"],
            "label": ["VIL", "REN"],
            "text": ["villa", "usine"],
        }
    )
    order.run_order(pd.concat([TEXTS, tests]), P, RUN_SETTINGS)
    assert seen
    assert not {"t1", "t2"} & set(seen)


def test_the_reported_score_is_the_final_models(toy):
    order.run_order(TEXTS, P, RUN_SETTINGS)
    for _, run in order.runs(order.EXPERIMENT).iterrows():
        history = mlflow.MlflowClient().get_metric_history(run["run_id"], "val_macro_f1")
        last = max(history, key=lambda metric: metric.step)
        assert last.step == int(run["params.updates"])
        assert last.value == pytest.approx(run["metrics.macro_f1"])


def test_the_fingerprint_follows_every_teacher_label():
    config = load_config()
    settings, model = config["training"] | config["research"], config["models"]["primary"]
    o, validation = train_validation(TEXTS)
    changed = P.assign(label=P["label"].replace({"VIL": "REN"}))
    assert order.fingerprint(settings, model, o, P, validation) != order.fingerprint(
        settings, model, o, changed, validation
    )


def test_real_bert_sees_the_gpu(real_bert):
    assert torch.cuda.is_available(), "PyTorch sees no GPU: install its CUDA build"


def test_real_bert_runs_every_condition(real_bert, mlruns):
    config = load_config()
    settings = config["training"] | config["research"] | {"passes": 1, "validation_points": 2}
    texts = load_texts()
    sample = pd.concat(
        texts[texts["partition"].eq(partition)].sample(n, random_state=13)
        for partition, n in [("train_original", 256), ("validation", 128)]
    )
    p = order.load_p(settings["p_excluded_classes"]).sample(128, random_state=13)
    results = order.run_order(sample, p, settings | {"seeds": [13]})
    assert list(results["condition"]) == settings["conditions"]
    assert results["macro_f1"].between(0, 1).all()
    stored = order.runs(order.EXPERIMENT)
    client = mlflow.MlflowClient()
    for run_id in stored["run_id"]:
        assert len(client.get_metric_history(run_id, "val_macro_f1")) == 2
        assert client.list_artifacts(run_id, "model")
    seconds = (stored["metrics.train_seconds"] / stored["params.updates"].astype(int)).mean()
    full = seconds * 4269 * len(settings["conditions"]) * len(config["training"]["seeds"]) / 3600
    print(f"\n{stored['params.device'].iloc[0]}: {seconds:.2f} s per update")
    print(f"the 12 runs of 4,269 updates: about {full:.1f} hours")
