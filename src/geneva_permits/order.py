"""The training-order experiment: CamemBERTav2 on original (O) and teacher (P) labels in five
arrangements, each the same number of updates over the same batches (research scope, section 4), and
the one scoring of their final models on the test partitions (sections 5 and 6)."""

import hashlib
import json
import tempfile
import time
from itertools import accumulate, chain, groupby

import mlflow
import numpy as np
import pandas as pd
import torch
from transformers import DataCollatorWithPadding, set_seed

from geneva_permits import camembert
from geneva_permits.config import TEACHER_DIR, load_config
from geneva_permits.evaluate import BOOTSTRAP, CLASSES, bootstrap, scores
from geneva_permits.holdout import dossiers
from geneva_permits.identity import rows_sha256
from geneva_permits.preprocess import load_texts, train_validation
from geneva_permits.tracking import git_commit, log_evaluation, runs, set_experiment, start_run

EXPERIMENT = "order"
TEST_EXPERIMENT = "order_test"  # the one scoring of the test partitions
# the batches of the sequential condition, with a new optimizer and schedule per stage
RESTARTED = {"p_then_o_restart": "p_then_o", "o_then_p_restart": "o_then_p"}
POOL_LABELS = TEACHER_DIR / "pool.json"
USED = [
    "passes",
    "batch_size",
    "learning_rate",
    "max_seq_length",
    "precision",
    "schedule",
    "warmup_ratio",
    "weight_decay",
    "adam_betas",
    "adam_epsilon",
    "max_grad_norm",
    "validation_points",
    "p_excluded_classes",
]


def load_p(excluded, path=POOL_LABELS):
    """The teacher's accepted labels, one row per distinct description: no UNDETERMINED and none
    of the excluded classes."""
    pool = pd.read_json(path, dtype={"record_key": "string", "description": "string"})
    accepted = pool[pool["category"].isin(CLASSES) & ~pool["category"].isin(excluded)]
    p = accepted.drop_duplicates("description")
    p = p.rename(columns={"description": "text", "category": "label"})
    return p[["record_key", "text", "label"]].reset_index(drop=True)


def cut(rows, size, rng):
    """One pass: the row positions shuffled and cut into batches."""
    shuffled = rng.permutation(rows)
    return [shuffled[i : i + size] for i in range(0, rows, size)]


def batch_order(condition, o_rows, p_rows, settings, seed):
    """(source, row positions) of every update.

    For one seed, the combined conditions share their batches and differ only in their order;
    original only runs as many updates over O.
    """
    condition = RESTARTED.get(condition, condition)
    rng = np.random.default_rng(seed)
    size, passes = settings["batch_size"], settings["passes"]
    o = [[("o", b) for b in cut(o_rows, size, rng)] for _ in range(passes)]
    p = [[("p", b) for b in cut(p_rows, size, rng)] for _ in range(passes)]
    if condition == "o_only":
        steps = sum(map(len, o + p))
        while sum(map(len, o)) < steps:
            o.append([("o", b) for b in cut(o_rows, size, rng)])
        return list(chain(*o))[:steps]
    if condition == "mixed":
        order = []
        for o_pass, p_pass in zip(o, p, strict=True):
            both = o_pass + p_pass
            order += [both[i] for i in rng.permutation(len(both))]
        return order
    if condition == "p_then_o":
        return list(chain(*p, *o))
    if condition == "o_then_p":
        return list(chain(*o, *p))
    raise ValueError(f"unknown condition {condition!r}")


def stage_lengths(condition, order):
    """The updates under each optimizer and schedule: one for the whole run, or one per source
    for a restarted condition."""
    if condition not in RESTARTED:
        return [len(order)]
    return [len(list(group)) for _, group in groupby(source for source, _ in order)]


def train(model, tokenizer, sources, order, validation, settings, device, stages=None):
    """Run the updates in order; the predictions of the final model on validation.

    Each stage starts a new optimizer and schedule over its updates; by default the whole run is
    one stage. Validation is also scored at evenly spaced points, for monitoring only.
    """
    collate = DataCollatorWithPadding(tokenizer)
    length = settings["max_seq_length"]
    features = {name: camembert.encode(tokenizer, rows, length) for name, rows in sources.items()}
    validation_loader = camembert.batches(tokenizer, validation, settings)
    stages = stages or [len(order)]
    starts = dict(zip(accumulate([1, *stages[:-1]]), stages, strict=True))  # first update: length
    loss_fn = torch.nn.CrossEntropyLoss()
    points = settings["validation_points"]
    checks = {round(len(order) * k / points) for k in range(1, points + 1)}
    losses = []
    model.train()
    for step, (source, rows) in enumerate(order, start=1):
        if step in starts:
            rate = settings["learning_rate"]
            tools = camembert.training_tools(model, rate, starts[step], settings, device)
        batch = collate([features[source][i] for i in rows])
        losses.append(camembert.update(model, batch, loss_fn, tools, settings, device))
        if step in checks:
            predictions = camembert.predict(model, validation_loader, device, settings["precision"])
            summary, _ = scores(validation["label"], predictions)
            metrics = {"val_macro_f1": summary["macro_f1"], "val_accuracy": summary["accuracy"]}
            mlflow.log_metrics(metrics | {"train_loss": float(np.mean(losses))}, step=step)
            losses = []
            model.train()
    return predictions


def fingerprint(settings, model_settings, o, p, validation):
    """SHA-256 of the settings the runs use, the pinned model and the rows they are given."""
    identity = {
        "settings": {name: settings[name] for name in USED},
        "model": {name: model_settings[name] for name in ["id", "revision"]},
        "data": {"o": rows_sha256(o), "p": rows_sha256(p), "validation": rows_sha256(validation)},
    }
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def run(condition, seed, data, settings, model_settings, run_fingerprint):
    """One logged run from the pretrained model; it stores the final model."""
    o, p, validation = data
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = camembert.load_tokenizer(model_settings)
    model = camembert.load_model(model_settings).to(device)
    order = batch_order(condition, len(o), len(p), settings, seed)
    stages = stage_lengths(condition, order)
    with start_run(run_name=f"order-{condition}-{seed}"):
        mlflow.log_params(
            {name: settings[name] for name in USED}
            | {
                "model": "camembert",
                "condition": condition,
                "seed": seed,
                "updates": len(order),
                "stages": "+".join(map(str, stages)),
                "o_rows": len(o),
                "p_rows": len(p),
                "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
                "fingerprint": run_fingerprint,
            }
        )
        start = time.time()
        sources = {"o": o, "p": p}
        predictions = train(model, tokenizer, sources, order, validation, settings, device, stages)
        mlflow.log_metric("train_seconds", time.time() - start)
        summary = log_evaluation(validation["label"], predictions)
        with tempfile.TemporaryDirectory() as directory:
            model.save_pretrained(directory)
            mlflow.log_artifacts(directory, "model")
    return {"condition": condition, "seed": seed} | summary


def finished(run_fingerprint):
    """Validation scores of the finished runs with this fingerprint, by condition and seed.

    Unfinished runs, from an interrupted command, are deleted.
    """
    done = runs(EXPERIMENT)
    if done.empty:
        return {}
    for run_id in done.loc[done["status"].ne("FINISHED"), "run_id"]:
        mlflow.delete_run(run_id)
    same = done[done["status"].eq("FINISHED") & done["params.fingerprint"].eq(run_fingerprint)]
    return {
        (r["params.condition"], int(r["params.seed"])): {
            "condition": r["params.condition"],
            "seed": int(r["params.seed"]),
            "macro_f1": r["metrics.macro_f1"],
            "accuracy": r["metrics.accuracy"],
        }
        for _, r in same.iterrows()
    }


def run_order(texts=None, p=None, settings=None):
    """Every condition and seed, skipping those already finished with the current fingerprint."""
    config = load_config()
    settings = settings or config["training"] | config["research"]
    o, validation = train_validation(load_texts() if texts is None else texts)
    p = load_p(settings["p_excluded_classes"]) if p is None else p
    model_settings = config["models"]["primary"]
    run_fingerprint = fingerprint(settings, model_settings, o, p, validation)
    set_experiment(EXPERIMENT)
    done = finished(run_fingerprint)
    data = (o, p, validation)
    return pd.DataFrame(
        done.get((condition, seed))
        or run(condition, seed, data, settings, model_settings, run_fingerprint)
        for condition in settings["conditions"]
        for seed in settings["seeds"]
    )


def trained(run_fingerprint, conditions, seeds):
    """The run id of every condition and seed among the finished runs with this fingerprint."""
    done = runs(EXPERIMENT)
    ids = {}
    if not done.empty:
        same = done[done["status"].eq("FINISHED") & done["params.fingerprint"].eq(run_fingerprint)]
        ids = {
            (r["params.condition"], int(r["params.seed"])): r["run_id"] for _, r in same.iterrows()
        }
    missing = [(c, s) for c in conditions for s in seeds if (c, s) not in ids]
    if missing:
        raise RuntimeError(f"no finished run with the current fingerprint for {missing}")
    return {(c, s): ids[(c, s)] for c in conditions for s in seeds}


def prediction_table(rows, predictions, seeds):
    """Every run's predictions beside the true labels, one column per condition and seed."""
    columns = {"record_key": rows["record_key"].to_numpy(), "label": rows["label"].to_numpy()}
    for condition, sets in predictions.items():
        columns |= {f"{condition} {seed}": p for seed, p in zip(seeds, sets, strict=True)}
    return pd.DataFrame(columns)


def run_test(texts=None, p=None, settings=None, plan=None):
    """Score the final model of every condition and seed once on each test partition; the
    bootstrap tables, by partition.

    Like holdout.run_test, it refuses a dirty tree and a second scoring once a bootstrap run has
    finished; the partial runs of an interrupted attempt are deleted and the rerun is tagged.
    """
    config = load_config()
    settings = settings or config["training"] | config["research"]
    plan = plan or config["evaluation"]["order_test"]
    if git_commit().endswith("-dirty"):
        raise RuntimeError("uncommitted changes: the test runs must carry a plain commit hash")
    texts = load_texts() if texts is None else texts
    o, validation = train_validation(texts)
    p = load_p(settings["p_excluded_classes"]) if p is None else p
    model_settings = config["models"]["primary"]
    run_fingerprint = fingerprint(settings, model_settings, o, p, validation)
    models = trained(run_fingerprint, settings["conditions"], settings["seeds"])
    set_experiment(TEST_EXPERIMENT)
    previous = runs(TEST_EXPERIMENT)
    if not previous.empty:
        names = previous.get("tags.mlflow.runName", pd.Series("", index=previous.index))
        if (names.eq("bootstrap") & previous["status"].eq("FINISHED")).any():
            raise RuntimeError("the test partitions were already scored (test_policy: once)")
        for run_id in previous["run_id"]:
            mlflow.delete_run(run_id)
    tests = {name: texts[texts["partition"].eq(name)] for name in plan["partitions"]}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = camembert.load_tokenizer(model_settings)
    loaders = {name: camembert.batches(tokenizer, rows, settings) for name, rows in tests.items()}
    predictions = {name: {} for name in tests}
    for (condition, seed), run_id in models.items():
        model = camembert.load_stored(run_id).to(device)
        for name, rows in tests.items():
            predicted = camembert.predict(model, loaders[name], device, settings["precision"])
            with start_run(run_name=f"{name}-{condition}-{seed}"):
                mlflow.log_params(
                    {
                        "model": "camembert",
                        "partition": name,
                        "condition": condition,
                        "seed": seed,
                        "trained_run": run_id,
                        "fingerprint": run_fingerprint,
                    }
                )
                log_evaluation(rows["label"], predicted)
            predictions[name].setdefault(condition, []).append(predicted)
    primary, *secondary = [
        tuple(pair) for pair in [plan["primary_contrast"], *plan["secondary_contrasts"]]
    ]
    roles = {" - ".join(pair): "secondary" for pair in secondary} | {" - ".join(primary): "primary"}
    tables = {}
    for name, rows in tests.items():
        table = bootstrap(rows["label"], predictions[name], dossiers(rows), [primary, *secondary])
        table.insert(0, "comparison", table.index.get_level_values("model").map(roles).fillna(""))
        tables[name] = table
    with start_run(run_name="bootstrap"):
        mlflow.log_params(BOOTSTRAP | {"groups": "base_dossier", "fingerprint": run_fingerprint})
        for name, rows in tests.items():
            mlflow.log_table(tables[name].reset_index(), f"bootstrap_{name}.json")
            mlflow.log_table(
                prediction_table(rows, predictions[name], settings["seeds"]),
                f"predictions_{name}.json",
            )
    if not previous.empty:
        note = f"after an interrupted attempt; {len(previous)} partial runs deleted"
        for run_id in runs(TEST_EXPERIMENT)["run_id"]:
            mlflow.MlflowClient().set_tag(run_id, "rerun", note)
    return pd.concat(tables, names=["partition"])
