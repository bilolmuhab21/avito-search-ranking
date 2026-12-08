import argparse
import gc
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from features import KEY, make_features, search_batches
from history import History, history_keys


def training_data(path):
    features, metadata, keys, impressions = [], [], [], []
    for batch in search_batches(path):
        batch = batch.sort_values(KEY).reset_index(drop=True)
        identifiers = history_keys(batch)
        impressions.append(identifiers.assign(day=batch.day.astype("int8"), target=batch.target.astype("int8")))
        active = batch.groupby("search_id", sort=False).target.transform("max").gt(0)
        keys.append(identifiers.loc[active])
        batch = batch.loc[active].reset_index(drop=True)
        if batch.empty:
            continue
        features.append(make_features(batch))
        metadata.append(batch[["search_id", "day", "target"]])
    history = History(pd.concat(impressions, ignore_index=True))
    return (pd.concat(features, ignore_index=True), pd.concat(metadata, ignore_index=True),
            pd.concat(keys, ignore_index=True), history)


def positions(scores, groups):
    return pd.Series(scores).groupby(groups, sort=False).rank(pct=True).to_numpy()


def ndcg(scores, meta):
    # Rows arrive sorted by item_id within each search. Stable sorting preserves ties.
    table = meta[["search_id", "target"]].assign(score=scores)

    def dcg(column):
        order = table.sort_values(column, ascending=False, kind="stable")
        rank = order.groupby("search_id", sort=False).cumcount() + 1
        top = rank <= 10
        gain = order.target[top] / np.log2(rank[top] + 1)
        return gain.groupby(order.search_id[top]).sum()

    ideal = dcg("target")
    return (dcg("score") / ideal[ideal > 0]).mean()


def fit_model(x, meta, objective, rounds):
    options = dict(objective=objective, learning_rate=0.045, num_leaves=31,
                   min_data_in_leaf=90, lambda_l2=5, feature_fraction=0.92,
                   num_threads=4, verbosity=-1, seed=42, force_col_wise=True)
    labels = meta.target.to_numpy()
    sizes = None
    if objective == "lambdarank":
        sizes = meta.groupby("search_id", sort=False).size().to_numpy()
        options.update(label_gain=[0, 1, 2, 3], lambdarank_truncation_level=13)
    data = lgb.Dataset(x, label=labels, group=sizes, categorical_feature=["category", "location_id"])
    return lgb.train(options, data, num_boost_round=rounds)


def choose_models(x, meta, keys, history):
    last = meta.day.max()
    train = meta.day < last - 1
    valid = meta.day == last
    val = meta.loc[valid].reset_index(drop=True)
    train_days = sorted(meta.loc[train, "day"].unique())
    train_x = x.loc[train].join(history.out_of_fold(keys.loc[train], meta.loc[train, "day"]))
    valid_x = x.loc[valid].join(history.lookup(keys.loc[valid], history.summarize(train_days)))
    print(f"Validation day {last}, {val.search_id.nunique()} active searches", flush=True)
    print(f"pctr NDCG@10 {ndcg(valid_x.pctr.to_numpy(), val):.8f}", flush=True)
    predictions, rounds = {}, {}
    for name in ["lambdarank", "regression"]:
        model = fit_model(train_x, meta.loc[train], name, 240)
        best = -1
        for n in [40, 80, 140, 240]:
            scores = model.predict(valid_x, num_iteration=n, num_threads=4)
            quality = ndcg(scores, val)
            print(f"{name} {n} trees: {quality:.8f}", flush=True)
            if quality > best:
                best, rounds[name] = quality, n
                predictions[name] = positions(scores, val.search_id)
        del model
    candidates = {}
    for weight in [0, 0.25, 0.5, 0.75, 1]:
        scores = weight * predictions["lambdarank"] + (1 - weight) * predictions["regression"]
        candidates[weight] = ndcg(scores, val)
    weight = max(candidates, key=candidates.get)
    print(f"Ranker weight {weight:g}, validation NDCG@10 {candidates[weight]:.8f}", flush=True)
    return rounds, {"lambdarank": weight, "regression": 1 - weight}


def run(data_dir, output):
    x, meta, keys, history = training_data(data_dir / "train.csv.gz")
    print(f"Training matrix {x.shape}", flush=True)
    rounds, weights = choose_models(x, meta, keys, history)
    x = x.join(history.out_of_fold(keys, meta.day))
    summaries = history.summarize(sorted(meta.day.unique()))
    models = {name: fit_model(x, meta, name, rounds[name]) for name in weights if weights[name]}
    del x, meta, keys
    gc.collect()
    predictions = []
    for batch in search_batches(data_dir / "test.csv.gz"):
        x = make_features(batch).join(history.lookup(history_keys(batch), summaries))
        scores = np.zeros(len(batch))
        for name, model in models.items():
            scores += weights[name] * positions(model.predict(x, num_threads=4), batch.search_id)
        predictions.append(batch[KEY].assign(score=scores))
    sample = pd.read_csv(data_dir / "sample_submission.csv", usecols=KEY, dtype="string")
    predictions = pd.concat(predictions, ignore_index=True)
    result = sample.merge(predictions, on=KEY, how="left", sort=False, validate="one_to_one")
    if len(predictions) != len(sample) or not np.isfinite(result.score).all():
        raise ValueError("Prediction keys differ from the submission template")
    result.to_csv(output, index=False)
    print(f"{output}: {len(result)} predictions", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train search ranking models and write test scores.")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("submission.csv"))
    args = parser.parse_args()
    run(args.data, args.output)
