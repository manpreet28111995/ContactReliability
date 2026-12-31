
"""Loading, labelling and planning-time features for SatNOGS pass records."""
import glob, gzip, json
import numpy as np
import pandas as pd

SATS = [67683, 69015, 63235, 68980, 98332, 66673, 25544, 66681, 60237, 98194]
SUCCESS, FAILURE = ("good",), ("bad", "failed")
T0 = pd.Timestamp("2026-11-01T00:00:00Z")


def read_jsonl(paths):
    rows = []
    for p in paths:
        op = gzip.open if str(p).endswith(".gz") else open
        with op(p, "rt") as fh:
            rows.extend(json.loads(line) for line in fh if line.strip())
    return rows


def hours(ts):
    return (ts - T0).dt.total_seconds() / 3600.0


def tle_epoch_hours(tle1):
    """Hours since T0 of the element-set epoch (columns 19-32 of TLE line 1)."""
    yy = tle1.str.slice(18, 20).astype(int)
    doy = tle1.str.slice(20, 32).astype(float)
    base = pd.to_datetime((2000 + yy).astype(str) + "-01-01", utc=True)
    return hours(base + pd.to_timedelta(doy - 1.0, unit="D"))


def load(paths, label_field="status", end_day=None):
    """One row per observation of the sampled satellites, sorted by start time."""
    df = pd.DataFrame(read_jsonl(paths)).drop_duplicates("id", keep="last")
    df = df[df.norad_cat_id.isin(SATS) & df.ground_station.notna()].copy()   # a pass needs a known station
    for c in ("start", "end"):
        df[c] = pd.to_datetime(df[c], utc=True)
    df["t_start"], df["t_end"] = hours(df.start), hours(df.end)
    if end_day is not None:
        df = df[df.t_start < 24.0 * end_day]
    if label_field == "status":
        ok, ko = df.status.isin(SUCCESS), df.status.isin(FAILURE)
    else:
        ok, ko = df.waterfall_status.eq("with-signal"), df.waterfall_status.eq("without-signal")
    df["y"] = np.where(ok, 1.0, np.where(ko, 0.0, np.nan))
    # station position and symbol rate are fixed properties of the station and transmitter; fill gaps from their
    # other records so that a blank field cannot signal how a particular pass ended
    for key, cols in (("ground_station", ["station_lat", "station_lng", "station_alt"]),
                      ("transmitter_uuid", ["transmitter_baud"])):
        for c in cols:
            df[c] = df[c].astype(float)
            df[c] = df[c].fillna(df.groupby(key)[c].transform("median"))
    df["duration_min"] = (df.t_end - df.t_start) * 60.0
    df["tle_age_h"] = (df.t_start - tle_epoch_hours(df.tle1)).clip(lower=0.0)
    for c in ("rise_azimuth", "set_azimuth"):
        rad = np.deg2rad(df[c].astype(float))
        df[c[:-8] + "_sin"], df[c[:-8] + "_cos"] = np.sin(rad), np.cos(rad)
    utc = df.t_start % 24.0
    local = (utc + df.station_lng.astype(float) / 15.0) % 24.0
    for name, h in (("utc", utc), ("local", local)):
        df[name + "_sin"], df[name + "_cos"] = np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)
    df["log_baud"] = np.log10(df.transmitter_baud.astype(float).clip(lower=1.0))
    df["freq_mhz"] = df.transmitter_downlink_low.astype(float) / 1e6
    df["transmitter_mode"] = df.transmitter_mode.fillna("unknown")
    return df.sort_values(["t_start", "id"]).reset_index(drop=True)


def as_key(key):
    """pandas returns scalar or tuple keys depending on the call; use tuples throughout."""
    return key if isinstance(key, tuple) else (key,)


class History:
    """Success counts per key using only passes that ended before a cut-off time."""

    def __init__(self, df):
        lab = df[df.y.notna()]
        self.p0 = None
        self.tables = {}
        for name, cols in (("st", ["ground_station"]), ("sat", ["norad_cat_id"]),
                           ("pair", ["ground_station", "norad_cat_id"])):
            tab = {}
            for key, g in lab.groupby(cols, sort=False):
                g = g.sort_values("t_end")
                tab[as_key(key)] = (g.t_end.to_numpy(), np.concatenate([[0.0], np.cumsum(g.y.to_numpy())]))
            self.tables[name] = (cols, tab)

    def counts(self, name, df, cutoff, window=None):
        cols, tab = self.tables[name]
        n, s = np.zeros(len(df)), np.zeros(len(df))
        for key, idx in df.groupby(cols, sort=False).indices.items():
            if as_key(key) not in tab:
                continue
            t, cs = tab[as_key(key)]
            hi = np.searchsorted(t, cutoff[idx], side="left")
            lo = 0 if window is None else np.searchsorted(t, cutoff[idx] - window, side="left")
            n[idx], s[idx] = hi - lo, cs[hi] - cs[lo]
        return n, s


HIST_SPEC = [("st", None), ("st", 72.0), ("sat", 24.0), ("sat", 6.0), ("pair", None)]
STATIC = ["max_altitude", "duration_min", "rise_sin", "rise_cos", "set_sin", "set_cos", "utc_sin", "utc_cos",
          "local_sin", "local_cos", "log_baud", "freq_mhz", "station_lat", "station_lng", "station_alt", "tle_age_h"]
CATEG = ["transmitter_mode", "norad_cat_id"]


def hist_names():
    out = []
    for name, w in HIST_SPEC:
        tag = name + ("" if w is None else f"{int(w)}h")
        out += [tag + "_rate", tag + "_logn"]
    return out


def features(df, hist, cutoff, p0, codes, alpha=5.0):
    """Feature matrix for contacts in df, with history known up to `cutoff` (hours since T0, per row)."""
    cols = [df[c].to_numpy(dtype=float) for c in STATIC]
    cols += [df[c].map(codes[c]).fillna(-1).to_numpy(dtype=float) for c in CATEG]
    for name, w in HIST_SPEC:
        n, s = hist.counts(name, df, cutoff, w)
        cols += [(s + alpha * p0) / (n + alpha), np.log1p(n)]
    return np.column_stack(cols)


def category_codes(train):
    codes = {}
    for c in CATEG:
        top = train[c].value_counts()
        codes[c] = {v: i for i, v in enumerate(top.index[:30])}
    return codes


FEATURE_NAMES = STATIC + CATEG + hist_names()
