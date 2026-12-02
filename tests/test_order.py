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


def test_the_restart_keeps_the_batches_of_p_then_o_and_splits_them_by_source():
    assert batches("p_then_o_restart") == batches("p_then_o")
    assert batches("o_then_p_restart") == batches("o_then_p")
    order_ = order.batch_order("p_then_o_restart", 10, 5, ORDER, 13)
    assert order.stage_lengths("p_then_o_restart", order_) == [4, 6]
    assert order.stage_lengths("p_then_o", order_) == [10]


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


def test_the_restart_gives_the_original_labels_a_new_optimizer_and_schedule(toy, monkeypatch):
    lengths = []
    tools = camembert.training_tools

    def recording(model, learning_rate, steps, settings, device):
        lengths.append(steps)
        return tools(model, learning_rate, steps, settings, device)

    monkeypatch.setattr(camembert, "training_tools", recording)
    conditions = ["p_then_o", "p_then_o_restart"]
    order.run_order(TEXTS, P, RUN_SETTINGS | {"conditions": conditions})
    assert lengths == [5, 2, 3]  # P: 2 batches, O: 3 batches
    stored = order.runs(order.EXPERIMENT).set_index("params.condition")["params.stages"]
    assert stored.to_dict() == {"p_then_o": "5", "p_then_o_restart": "2+3"}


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


TEST_TEXTS = pd.concat(
    [
        TEXTS,
        pd.DataFrame(
            {
                "record_key": [f"t{i}" for i in range(6)],
                "partition": ["test_recent"] * 4 + ["test_historical"] * 2,
                "label": ["VIL", "REN", "PI", "REN", "NOU", "EQU"],
                "text": ["villa", "bureaux", "jardin", "bureaux", "immeuble", "route"],
            }
        ),
    ],
    ignore_index=True,
)
PLAN = {
    "partitions": ["test_recent", "test_historical"],
    "primary_contrast": ["p_then_o", "o_only"],
    "secondary_contrasts": [["o_only", "p_then_o"]],
}


@pytest.fixture
def trained(toy, monkeypatch):
    """The toy runs of every condition, to be scored from a clean tree."""
    monkeypatch.setattr(order, "git_commit", lambda: "0" * 40)
    monkeypatch.setattr(order, "dossiers", lambda rows: rows["record_key"])
    order.run_order(TEST_TEXTS, P, RUN_SETTINGS)


def test_the_test_scores_every_final_model_once_on_each_partition(trained):
    table = order.run_test(TEST_TEXTS, P, RUN_SETTINGS, PLAN)
    assert table.index.get_level_values("partition").unique().tolist() == PLAN["partitions"]
    assert table.loc["test_recent"].index.get_level_values("model").unique().tolist() == [
        "o_only",
        "p_then_o",
        "p_then_o - o_only",
        "o_only - p_then_o",
    ]
    assert table.loc[("test_recent", "p_then_o - o_only", "macro_f1"), "comparison"] == "primary"
    assert table.loc[("test_recent", "o_only - p_then_o", "f1_AFF"), "comparison"] == "secondary"
    assert table["estimate"].between(-1, 1).all()
    scored = order.runs(order.TEST_EXPERIMENT).set_index("tags.mlflow.runName")
    assert sorted(scored.index) == sorted(
        ["bootstrap"]
        + [f"{p}-{c}-13" for p in PLAN["partitions"] for c in RUN_SETTINGS["conditions"]]
    )
    stored = order.runs(order.EXPERIMENT).set_index("params.condition")["run_id"]
    assert scored.loc["test_recent-p_then_o-13", "params.trained_run"] == stored["p_then_o"]
    predictions = mlflow.load_table(
        "predictions_test_historical.json", run_ids=[scored.loc["bootstrap", "run_id"]]
    )
    assert predictions.columns.tolist() == ["record_key", "label", "o_only 13", "p_then_o 13"]
    assert predictions["record_key"].tolist() == ["t4", "t5"]


def test_the_test_is_scored_once_and_only_from_a_clean_tree(trained, monkeypatch):
    order.run_test(TEST_TEXTS, P, RUN_SETTINGS, PLAN)
    with pytest.raises(RuntimeError, match="already scored"):
        order.run_test(TEST_TEXTS, P, RUN_SETTINGS, PLAN)
    monkeypatch.setattr(order, "git_commit", lambda: "0" * 40 + "-dirty")
    with pytest.raises(RuntimeError, match="uncommitted changes"):
        order.run_test(TEST_TEXTS, P, RUN_SETTINGS, PLAN)


def test_the_test_scores_only_models_of_the_current_data(trained):
    changed = P.assign(label=P["label"].replace({"VIL": "REN"}))
    with pytest.raises(RuntimeError, match="no finished run"):
        order.run_test(TEST_TEXTS, changed, RUN_SETTINGS, PLAN)
    assert order.runs(order.TEST_EXPERIMENT).empty


def test_an_interrupted_attempt_is_deleted_and_the_rerun_tagged(trained):
    order.set_experiment(order.TEST_EXPERIMENT)
    mlflow.start_run(run_name="test_recent-o_only-13")
    mlflow.end_run("FAILED")
    order.run_test(TEST_TEXTS, P, RUN_SETTINGS, PLAN)
    scored = order.runs(order.TEST_EXPERIMENT)
    assert len(scored) == 5
    assert scored["tags.rerun"].eq("after an interrupted attempt; 1 partial runs deleted").all()


def test_the_test_plan_names_trained_conditions_and_puts_the_recent_test_first():
    config = load_config()
    plan = config["evaluation"]["order_test"]
    pairs = [plan["primary_contrast"], *plan["secondary_contrasts"]]
    assert {c for pair in pairs for c in pair} <= set(config["training"]["conditions"])
    assert plan["partitions"] == ["test_recent", "test_historical"]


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
