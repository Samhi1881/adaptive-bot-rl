"""Chunked preprocessing: raw Zeek-derived CSV -> sequential traffic windows.

    python -m data_pipeline.preprocess --raw data/raw/iot_sfc_v8/<file>.csv \
        [--window-seconds 5] [--chunksize 500000] [--column-map '{"ts": "..."}'] \
        [--holdout-attacks slowloris,...] [--seed 0] [--max-rows N]

Pipeline
 1. Resolve columns (columns.py); fail loudly if timestamp/label are missing.
 2. Pass 1: global min/max timestamp (reads only the timestamp column).
 3. Pass 2: per chunk -> drop duplicates (by record identity: ts, uid, log_type, sensor, 5-tuple), drop `ambiguous_*` rows, clean, aggregate into
    (window, is_malicious) sufficient statistics (features.py).
 4. Build windows, label dominant attack type, derive attack sessions, split
    by SESSION (never inside a session) with a seeded shuffle.
 5. Fit the feature scaler and the server-capacity estimate on TRAIN windows only.
 6. Write windows.parquet, split manifest and preprocessing metadata.

Known limitations (also in README): duplicate removal is per chunk; unique
source/port counts use 64-bit hashes (collision probability negligible but
non-zero); attack sessions are derived from the data rather than from
all_attacks_logs.json, whose schema was not available for inspection.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from .columns import resolve_columns, require
from .constants import DATASET, METADATA_DIR, PROCESSED_DIR, SPLITS_DIR
from .features import FEATURE_NAMES, STAT_NAMES, features_from_stats

NA = ["-", "(empty)", ""]
BENIGN_TOKENS = {"0", "benign", "normal", "false", "none", "no", "legitimate", "nan", ""}
REJ_STATES = {"REJ", "RSTO", "RSTOS0", "RSTR", "RSTRH"}
ADDITIVE = [s for s in STAT_NAMES if s not in ("n_src", "n_dport")]

# Columns actually read. (attacker_role etc. are not needed.)
USED_FIELDS = ("ts", "label", "attack_type", "proto", "service", "duration", "orig_bytes", "resp_bytes",
               "orig_pkts", "conn_state", "src_ip", "dst_port", "label_source", "window_id",
               # identity columns, used only to build a safe duplicate key
               "uid", "log_type", "sensor_ip", "src_port", "dst_ip")
# A record's identity. Rows are duplicates only if ALL of these agree. Deduplicating on just the loaded
# analysis columns would wrongly merge distinct records (e.g. a conn and a dns row of the same flow).
DEDUPE_KEYS = ("ts", "uid", "log_type", "sensor_ip", "src_ip", "src_port", "dst_ip", "dst_port")


def dedupe(df: pd.DataFrame, cols: Dict[str, str]) -> pd.DataFrame:
    """Drop exact duplicate records using the identity key. The dataset authors already de-duplicated
    within each node and log type, so few or none are expected. Needs at least `ts` and 3 identity columns;
    otherwise falls back to whole-row comparison over every loaded column (a documented limitation)."""
    subset = [cols[k] for k in DEDUPE_KEYS if k in cols]
    if len(subset) < 4:
        return df.drop_duplicates()
    return df.drop_duplicates(subset=subset)


def drop_ambiguous(df: pd.DataFrame, cols: Dict[str, str], keep: bool = False):
    """Remove `ambiguous_*` records (attacker-side traffic outside the labelling rules). Their binary label is
    not trustworthy, and counting them as legitimate traffic would penalise correct blocking.
    Returns (df, Counter of dropped label_source values)."""
    if keep or "label_source" not in cols:
        return df, Counter()
    ls = df[cols["label_source"]].astype(str).str.strip().str.lower()
    amb = ls.str.startswith("ambiguous")
    if not amb.any():
        return df, Counter()
    return df[~amb], Counter(ls[amb].tolist())


# ------------------------------------------------------------------ parsing
def parse_timestamp(s: pd.Series) -> pd.Series:
    """Epoch seconds as float64 (NaN where unparseable). Accepts epoch s/ms or date strings."""
    num = pd.to_numeric(s, errors="coerce")
    if num.notna().mean() > 0.9:
        med = num.median()
        return (num / 1000.0 if med > 1e11 else num).astype("float64")
    dt = pd.to_datetime(s, errors="coerce", utc=True)
    return (dt - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().astype("float64")


def parse_label(s: pd.Series) -> pd.Series:
    num = pd.to_numeric(s, errors="coerce")
    if num.notna().mean() > 0.9:
        return (num.fillna(0) != 0)
    return ~s.astype(str).str.strip().str.lower().isin(BENIGN_TOKENS)


def _num(df: pd.DataFrame, col: Optional[str]) -> pd.Series:
    if col is None:
        return pd.Series(np.nan, index=df.index)
    return np.log1p(pd.to_numeric(df[col], errors="coerce").clip(lower=0))


def _str(df: pd.DataFrame, col: Optional[str], upper=False) -> pd.Series:
    if col is None:
        return pd.Series("", index=df.index)
    s = df[col].astype(str).str.strip()
    return s.str.upper() if upper else s.str.lower()


# ------------------------------------------------------------------ chunk aggregation
def _prepare(df: pd.DataFrame, cols: Dict[str, str], t0: float, window_s: float) -> pd.DataFrame:
    ts = parse_timestamp(df[cols["ts"]])
    mal = parse_label(df[cols["label"]])
    if "attack_type" in cols:
        at = _str(df, cols["attack_type"])
        at = at.str.replace(r"[^a-z0-9]+", "_", regex=True).str.strip("_")
        at = at.where(mal & ~at.isin(BENIGN_TOKENS), "none")
        at = at.where(~mal | (at != "none"), "unknown_attack")
    else:
        at = pd.Series(np.where(mal, "unknown_attack", "none"), index=df.index)
    proto, svc = _str(df, cols.get("proto")), _str(df, cols.get("service"))
    state = _str(df, cols.get("conn_state"), upper=True)
    out = pd.DataFrame({
        "ts": ts, "mal": mal.astype(bool), "atype": at,
        "ld": _num(df, cols.get("duration")), "lob": _num(df, cols.get("orig_bytes")),
        "lrb": _num(df, cols.get("resp_bytes")), "lop": _num(df, cols.get("orig_pkts")),
        "tcp": (proto == "tcp").astype("int64"), "udp": (proto == "udp").astype("int64"),
        "s0": (state == "S0").astype("int64"), "rej": state.isin(REJ_STATES).astype("int64"),
        "http": svc.str.contains("http", regex=False).astype("int64"),
        "mqtt": svc.str.contains("mqtt", regex=False).astype("int64"),
        "ssh": svc.str.contains("ssh", regex=False).astype("int64"),
        "dns": svc.str.contains("dns", regex=False).astype("int64"),
        "ssl": svc.str.contains("ssl|tls", regex=True).astype("int64"),
    })
    if "window_id" in cols:
        wid = pd.to_numeric(df[cols["window_id"]], errors="coerce").fillna(-1).astype("int64")
        out["wid"] = np.where(mal.to_numpy(), wid.to_numpy(), -1)
    else:
        out["wid"] = -1
    out["src_h"] = (pd.util.hash_pandas_object(df[cols["src_ip"]].astype(str), index=False).to_numpy()
                    if "src_ip" in cols else 0)
    out["dp_h"] = (pd.util.hash_pandas_object(df[cols["dst_port"]].astype(str), index=False).to_numpy()
                   if "dst_port" in cols else 0)
    out = out[out["ts"].notna()].copy()
    out["w"] = np.floor((out["ts"] - t0) / window_s).astype("int64")
    return out


def _aggregate(o: pd.DataFrame) -> pd.DataFrame:
    g = o.groupby(["w", "mal"])
    agg = g.agg(n=("ts", "size"),
                cnt_dur=("ld", "count"), s_dur=("ld", "sum"), cnt_ob=("lob", "count"), s_ob=("lob", "sum"),
                cnt_rb=("lrb", "count"), s_rb=("lrb", "sum"), cnt_op=("lop", "count"), s_op=("lop", "sum"),
                tcp=("tcp", "sum"), udp=("udp", "sum"), s0=("s0", "sum"), rej=("rej", "sum"),
                http=("http", "sum"), mqtt=("mqtt", "sum"), ssh=("ssh", "sum"), dns=("dns", "sum"),
                ssl=("ssl", "sum"))
    return agg[ADDITIVE].astype("float64")


def _read_chunks(csv: Path, usecols: Sequence[str], chunksize: int, max_rows: Optional[int]) -> Iterable[pd.DataFrame]:
    return pd.read_csv(csv, usecols=list(usecols), chunksize=chunksize, nrows=max_rows,
                       low_memory=False, na_values=NA, dtype=str)


# ------------------------------------------------------------------ sessions / splits
def derive_sessions(windows: pd.DataFrame, min_mal_frac: float, gap_windows: int, max_benign_block: int) -> pd.DataFrame:
    """Add `session_class` and `session_id`. A session is a run of consecutive time bins with the same
    dominant attack type (or benign background, chopped into blocks of `max_benign_block`).
    If the data carries official attack-window ids (`official_window` column, -1 = none) a CHANGE of
    official window starts a new session; bins without an id inherit the current one, so a window is not
    fragmented by edge bins whose malicious rows lack the id."""
    tot = windows["ben__n"] + windows["mal__n"]
    frac = np.where(tot > 0, windows["mal__n"] / np.maximum(tot, 1), 0.0)
    cls = np.where(frac >= min_mal_frac, windows["attack_type"], "none")
    ow = windows["official_window"].to_numpy() if "official_window" in windows else np.full(len(windows), -1)
    ids, cur, run_len, prev_w, prev_c, cur_ow = [], -1, 0, None, None, -1
    for w, c, o in zip(windows.index.to_numpy(), cls, ow):
        new = (prev_c is None or c != prev_c or (w - prev_w) > gap_windows
               or (c == "none" and run_len >= max_benign_block)
               or (c != "none" and o >= 0 and cur_ow >= 0 and o != cur_ow))
        if new:
            cur += 1
            run_len = 0
            cur_ow = -1
        if c != "none" and o >= 0:
            cur_ow = int(o)
        ids.append(cur)
        run_len += 1
        prev_w, prev_c = w, c
    windows["session_class"] = cls
    windows["session_id"] = ids
    return windows


def split_sessions(sess: pd.DataFrame, seed: int, ratios=(0.7, 0.15, 0.15),
                   holdout: Sequence[str] = ()) -> Dict[int, str]:
    """sess has columns session_id, session_class. Returns {session_id: split}. Splitting is per class."""
    if abs(sum(ratios) - 1) > 1e-9:
        raise ValueError("ratios must sum to 1")
    rng = np.random.default_rng(seed)
    out: Dict[int, str] = {}
    for cls, grp in sess.groupby("session_class"):
        ids = grp["session_id"].to_numpy().copy()
        rng.shuffle(ids)
        n = len(ids)
        if cls in holdout:
            for i in ids:
                out[int(i)] = "test"
            continue
        if n == 1:
            n_val = n_test = 0
        elif n == 2:
            n_val, n_test = 0, 1
        else:
            n_val, n_test = max(1, round(n * ratios[1])), max(1, round(n * ratios[2]))
        for k, i in enumerate(ids):
            out[int(i)] = "test" if k < n_test else "val" if k < n_test + n_val else "train"
    return out


# ------------------------------------------------------------------ main pipeline
def preprocess(raw_csv: Path, out_dir: Path = PROCESSED_DIR, window_seconds: float = 5.0,
               chunksize: int = 500_000, column_map: Optional[Dict[str, str]] = None,
               holdout_attacks: Sequence[str] = (), seed: int = 0, max_rows: Optional[int] = None,
               min_mal_frac: float = 0.05, gap_windows: int = 3, max_benign_block: int = 600,
               metadata_dir: Path = METADATA_DIR, splits_dir: Path = SPLITS_DIR,
               keep_ambiguous: bool = False) -> dict:
    if window_seconds <= 0 or chunksize <= 0:
        raise ValueError("window_seconds and chunksize must be positive")
    raw_csv = Path(raw_csv)
    if not raw_csv.exists():
        raise FileNotFoundError(raw_csv)
    t_start = time.time()
    header = pd.read_csv(raw_csv, nrows=0).columns
    resolution = resolve_columns(header, column_map)
    cols = require(resolution)
    usecols = sorted({cols[k] for k in USED_FIELDS if k in cols})

    # pass 1: time range
    t_min, t_max, n_rows_seen = np.inf, -np.inf, 0
    for ch in _read_chunks(raw_csv, [cols["ts"]], chunksize, max_rows):
        ts = parse_timestamp(ch[cols["ts"]]).dropna()
        n_rows_seen += len(ch)
        if len(ts):
            t_min, t_max = min(t_min, ts.min()), max(t_max, ts.max())
    if not np.isfinite(t_min):
        raise ValueError("no parseable timestamps found")

    # pass 2: aggregate
    parts: List[pd.DataFrame] = []
    src_sets: Dict[tuple, set] = defaultdict(set)
    dp_sets: Dict[tuple, set] = defaultdict(set)
    atypes: Dict[int, Counter] = defaultdict(Counter)
    wids: Dict[int, Counter] = defaultdict(Counter)
    amb_dropped: Counter = Counter()
    n_dupes = n_bad_ts = n_used = 0
    for ch in _read_chunks(raw_csv, usecols, chunksize, max_rows):
        before = len(ch)
        ch = dedupe(ch, cols)
        n_dupes += before - len(ch)
        ch, amb = drop_ambiguous(ch, cols, keep_ambiguous)
        amb_dropped.update(amb)
        o = _prepare(ch, cols, t_min, window_seconds)
        n_bad_ts += len(ch) - len(o)
        n_used += len(o)
        if o.empty:
            continue
        parts.append(_aggregate(o))
        for (w, m), arr in o.groupby(["w", "mal"])["src_h"].unique().items():
            src_sets[(int(w), bool(m))].update(np.atleast_1d(arr).tolist())
        for (w, m), arr in o.groupby(["w", "mal"])["dp_h"].unique().items():
            dp_sets[(int(w), bool(m))].update(np.atleast_1d(arr).tolist())
        for (w, a), c in o[o["mal"]].groupby(["w", "atype"]).size().items():
            atypes[int(w)][a] += int(c)
        for (w, wid), c in o[o["wid"] >= 0].groupby(["w", "wid"]).size().items():
            wids[int(w)][int(wid)] += int(c)
    if not parts:
        raise ValueError("no usable rows after cleaning")

    tot = pd.concat(parts).groupby(level=["w", "mal"]).sum()
    zero = pd.DataFrame(0.0, index=pd.Index([], name="w"), columns=ADDITIVE)
    ben = tot.xs(False, level="mal") if False in tot.index.get_level_values("mal") else zero
    mal = tot.xs(True, level="mal") if True in tot.index.get_level_values("mal") else zero
    win = ben.add_prefix("ben__").join(mal.add_prefix("mal__"), how="outer").fillna(0.0)
    for grp, flag in (("ben", False), ("mal", True)):
        win[f"{grp}__n_src"] = [len(src_sets.get((int(w), flag), ())) for w in win.index]
        win[f"{grp}__n_dport"] = [len(dp_sets.get((int(w), flag), ())) for w in win.index]
    win = win.sort_index()
    win["attack_type"] = [atypes[int(w)].most_common(1)[0][0] if atypes.get(int(w)) else "none" for w in win.index]
    win["ts_start"] = t_min + win.index.to_numpy() * window_seconds
    win["official_window"] = [wids[int(w)].most_common(1)[0][0] if wids.get(int(w)) else -1 for w in win.index]

    win = derive_sessions(win, min_mal_frac, gap_windows, max_benign_block)
    sess = win.groupby("session_id").agg(session_class=("session_class", "first"), n_windows=("session_class", "size")).reset_index()
    mapping = split_sessions(sess, seed, holdout=[h.strip().lower() for h in holdout_attacks])
    win["split"] = win["session_id"].map(mapping)

    # TRAIN-only fits
    S = {s: (win[f"ben__{s}"] + win[f"mal__{s}"]).to_numpy() for s in STAT_NAMES}
    F = features_from_stats(S)
    tr = (win["split"] == "train").to_numpy()
    if tr.sum() < 2:
        raise ValueError("fewer than 2 training windows; use a longer file / smaller window / different seed")
    lo, hi = np.quantile(F[tr], 0.01, axis=0), np.quantile(F[tr], 0.99, axis=0)
    hi = np.where(hi <= lo, lo + 1.0, hi)
    n_tot = S["n"]
    capacity = float(max(np.quantile(n_tot[tr], 0.99), 1.0))
    ben_median = float(max(np.median(win.loc[tr, "ben__n"]), 1.0))

    out_dir, metadata_dir, splits_dir = Path(out_dir), Path(metadata_dir), Path(splits_dir)
    for d in (out_dir, metadata_dir, splits_dir):
        d.mkdir(parents=True, exist_ok=True)
    win.reset_index().rename(columns={"w": "window_id"}).to_parquet(out_dir / "windows.parquet", index=False)

    meta = {
        "dataset": DATASET, "raw_file": raw_csv.name, "created_unix": time.time(),
        "elapsed_s": round(time.time() - t_start, 1), "python": platform.python_version(),
        "pandas": pd.__version__, "seed": seed,
        "params": {"window_seconds": window_seconds, "chunksize": chunksize, "max_rows": max_rows,
                   "min_mal_frac": min_mal_frac, "gap_windows": gap_windows,
                   "max_benign_block": max_benign_block, "holdout_attacks": list(holdout_attacks),
                   "keep_ambiguous": keep_ambiguous},
        "column_resolution": resolution,
        "rows": {"seen": n_rows_seen, "duplicates_dropped_per_chunk": n_dupes,
                 "ambiguous_dropped": int(sum(amb_dropped.values())), "ambiguous_by_reason": dict(amb_dropped),
                 "unparseable_timestamp_dropped": n_bad_ts, "used": n_used},
        "official_windows_used": sorted({k for c in wids.values() for k in c}).__len__(),
        "windows": {"total": int(len(win)), "by_split": win["split"].value_counts().to_dict(),
                    "by_class_and_split": {c: g["split"].value_counts().to_dict()
                                           for c, g in win.groupby("session_class")}},
        "feature_names": list(FEATURE_NAMES),
        "scaler": {"lo": lo.tolist(), "hi": hi.tolist(), "fit_on": "train windows only, 1st-99th percentile"},
        "capacity_records_per_window": capacity, "benign_median_records_per_window": ben_median,
        "t0": float(t_min), "t1": float(t_max),
    }
    (metadata_dir / "preprocess_config.json").write_text(json.dumps(meta, indent=2, default=str))
    (out_dir / "preprocess_config.json").write_text(json.dumps(meta, indent=2, default=str))
    manifest = [{"session_id": int(r.session_id), "class": r.session_class, "n_windows": int(r.n_windows),
                 "split": mapping[int(r.session_id)]} for r in sess.itertuples()]
    (splits_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=2))
    return meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=PROCESSED_DIR)
    ap.add_argument("--window-seconds", type=float, default=5.0)
    ap.add_argument("--chunksize", type=int, default=500_000)
    ap.add_argument("--column-map", type=json.loads, default=None, help='JSON, e.g. \'{"ts":"timestamp"}\'')
    ap.add_argument("--holdout-attacks", type=lambda s: [x for x in s.split(",") if x], default=[])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--keep-ambiguous", action="store_true",
                    help="keep ambiguous_* records (default: drop; their label is unreliable)")
    a = ap.parse_args(argv)
    try:
        meta = preprocess(a.raw, a.out, a.window_seconds, a.chunksize, a.column_map,
                          a.holdout_attacks, a.seed, a.max_rows, keep_ambiguous=a.keep_ambiguous)
    except (ValueError, FileNotFoundError) as e:
        print(f"ERROR: {e}")
        return 1
    print(json.dumps({k: meta[k] for k in ("rows", "windows", "capacity_records_per_window")}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
