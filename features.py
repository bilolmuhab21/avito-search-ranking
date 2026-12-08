import re
from functools import lru_cache

import numpy as np
import pandas as pd


KEY = ["search_id", "item_id"]
WORDS = re.compile(r"[a-zа-яё]+|[0-9]+")


@lru_cache(maxsize=60_000)
def tokens(text):
    words = WORDS.findall(text.lower().replace("ё", "е"))
    return tuple(word[:5] if len(word) > 5 else word for word in words)


def text_match(query, title):
    q, t = tokens(query), tokens(title)
    qs, ts = set(q), set(t)
    overlap = qs & ts
    numbers = {word for word in qs if word.isdigit()}
    return (
        len(q), len(t), len(overlap) / max(1, len(qs)),
        len(overlap) / max(1, len(qs | ts)),
        len(numbers & ts) / max(1, len(numbers)),
        bool(q and t and q[0] == t[0]),
        bool(q and " ".join(q) in " ".join(t)),
    )


def search_batches(path, chunk_size=80_000):
    """Keep complete searches together across CSV chunk boundaries."""
    tail = pd.DataFrame()
    for chunk in pd.read_csv(path, chunksize=chunk_size, dtype={k: "string" for k in KEY}):
        frame = pd.concat([tail, chunk], ignore_index=True)
        if not frame.search_id.is_monotonic_increasing:
            raise ValueError(f"{path} must be sorted by search_id")
        last = frame.search_id.eq(frame.search_id.iloc[-1])
        tail = frame.loc[last].copy()
        if (~last).any():
            yield frame.loc[~last].reset_index(drop=True)
    if not tail.empty:
        yield tail.reset_index(drop=True)


def make_features(frame):
    search = frame.search_id
    numeric = frame.drop(columns=[*KEY, "query", "title", "target", "day"], errors="ignore")
    features = numeric.astype("float32").copy()
    features["log_price"] = np.log1p(frame.price.clip(lower=0))
    features["user_price_distance"] = frame.price_vs_user_logcat_median_7d.abs()
    features["search_size"] = search.groupby(search, sort=False).transform("size")
    groups = frame.groupby("search_id", sort=False)
    for name in ["location_id", "title", "price"]:
        frequency = frame.groupby(["search_id", name], sort=False, dropna=False)[name].transform("size")
        features[name + "_share"] = frequency / features.search_size
    for name in ["pctr", "log_price", "item_age_days", "user_price_distance"]:
        group = features[name].groupby(search, sort=False)
        features[name + "_rank"] = group.rank(pct=True)
        features[name + "_vs_median"] = features[name] - group.transform("median")
    features["pctr_gap"] = groups.pctr.transform("max") - frame.pctr
    features["price_deviation"] = features.log_price_vs_median.abs()
    features["location_pctr"] = frame.groupby(["search_id", "location_id"], dropna=False).pctr.transform("mean")
    features["viewed_share"] = frame.user_item_views_7d.gt(0).groupby(search).transform("mean")
    matches = [text_match(q, t) for q, t in zip(frame["query"].fillna(""), frame.title.fillna(""))]
    names = ["query_words", "title_words", "query_coverage", "jaccard", "number_coverage", "first_word", "phrase"]
    text_features = pd.DataFrame(matches, columns=names, index=frame.index, dtype="float32")
    text_features["coverage_rank"] = text_features.query_coverage.groupby(search).rank(pct=True)
    return pd.concat([features, text_features], axis=1).astype("float32")
