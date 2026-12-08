import numpy as np
import pandas as pd


def history_keys(frame):
    def hashed(series):
        return pd.util.hash_pandas_object(series, index=False).to_numpy(dtype="uint64")

    q = hashed(frame["query"].fillna("").str.lower().str.strip())
    title = hashed(frame.title.fillna("").str.lower().str.strip())
    location = hashed(frame.location_id.fillna(-1).astype("int64"))
    price_band = hashed(np.log1p(frame.price.clip(lower=0)).mul(4).round().fillna(-1).astype("int64"))
    mix = np.uint64(11400714819323198485)
    return pd.DataFrame({
        "item": hashed(frame.item_id), "title": title,
        "query_location": q * mix + location, "query_title": q * mix + title,
        "query_price": q * mix + price_band,
    }, index=frame.index)


class History:
    def __init__(self, rows):
        self.columns = [name for name in rows if name not in ("day", "target")]
        self.daily = {}
        for day, block in rows.groupby("day", sort=True):
            self.daily[day] = {
                name: block.groupby(name, sort=False).target.agg(["size", "sum"]).astype("int32")
                for name in self.columns
            }

    def summarize(self, days):
        result = {}
        for name in self.columns:
            parts = [self.daily[day][name] for day in days]
            totals = pd.concat(parts).groupby(level=0, sort=False).sum()
            result[name] = totals
        return result

    def lookup(self, keys, summaries):
        columns = {}
        for name in self.columns:
            counts = summaries[name].reindex(keys[name], fill_value=0)
            shown = counts["size"].to_numpy(dtype="float32")
            gain = counts["sum"].to_numpy(dtype="float32")
            columns[name + "_shows"] = np.log1p(shown)
            columns[name + "_response"] = (gain + 0.2) / (shown + 10)
        return pd.DataFrame(columns, index=keys.index)

    def out_of_fold(self, keys, day):
        blocks = []
        days = sorted(day.unique())
        for held_out in days:
            scores = self.summarize([d for d in days if d != held_out])
            blocks.append(self.lookup(keys.loc[day.eq(held_out)], scores))
        return pd.concat(blocks).sort_index()
