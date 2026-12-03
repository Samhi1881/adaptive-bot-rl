"""Dataset pipeline tests. They run on a SYNTHETIC fixture that follows the real IoT-SFC column layout
(tests/fixtures.py). That validates code paths only; it says nothing about the real IoT-SFC data.
Column and attack-type NAMES in tests/real_schema.py are copied from the dataset's own documentation."""
import json

import numpy as np
import pandas as pd
import pytest
from gymnasium.utils.env_checker import check_env

from data_pipeline.columns import resolve_columns, require
from data_pipeline.features import FEATURE_NAMES, STAT_NAMES
from data_pipeline.inspect_schema import inspect
from data_pipeline.preprocess import parse_label, parse_timestamp, preprocess, split_sessions
from environment.factory import make_dataset_env
from tests.fixtures import ATTACKS, N_OFFICIAL_WINDOWS, make_zeek_csv
from tests.real_schema import REAL_ATTACK_WINDOWS, REAL_IOT_SFC_COLUMNS


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    return make_zeek_csv(tmp_path_factory.mktemp("raw") / "fixture.csv", seed=0)


def run_pre(raw, tmp_path, name="p", **kw):
    out = tmp_path / name
    meta = preprocess(raw, out, metadata_dir=tmp_path / f"{name}_meta", splits_dir=tmp_path / f"{name}_splits",
                      window_seconds=5.0, **kw)
    return out, meta, pd.read_parquet(out / "windows.parquet")


@pytest.fixture(scope="module")
def processed(raw, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("proc")
    out, meta, df = run_pre(raw, tmp, chunksize=20_000, seed=1)
    return out, meta, df


# ------------------------------------------------------------ column resolution
def test_every_field_resolves_exactly_on_the_real_iot_sfc_header():
    r = resolve_columns(REAL_IOT_SFC_COLUMNS)
    assert len(REAL_IOT_SFC_COLUMNS) == 87
    expect = {"ts": "ts", "label": "attack", "attack_type": "type_of_attack", "src_ip": "orig_h", "dst_ip": "resp_h",
              "dst_port": "resp_p", "src_port": "orig_p", "uid": "uid", "log_type": "log_type",
              "sensor_ip": "sensor_ip", "label_source": "label_source", "window_id": "window_id",
              "proto": "proto", "service": "service", "duration": "duration", "orig_bytes": "orig_bytes",
              "resp_bytes": "resp_bytes", "orig_pkts": "orig_pkts", "resp_pkts": "resp_pkts",
              "conn_state": "conn_state"}
    for k, col in expect.items():
        assert r[k]["column"] == col and r[k]["status"] == "exact", (k, r[k])
    assert require(r)["label"] == "attack"


def test_suffix_matching_requires_a_separator():
    # real header has `fuid` (files.log id): it must not be mistaken for `uid`
    assert resolve_columns(["ts", "attack", "fuid"])["uid"]["column"] is None
    # `file_duration` also exists in the real header, but the exact `duration` column wins over suffix matches
    r = resolve_columns(["ts", "attack", "file_duration", "duration"])
    assert r["duration"]["column"] == "duration" and r["duration"]["status"] == "exact"
    r = resolve_columns(["conn.ts", "conn.duration", "x.attack"])
    assert r["ts"]["column"] == "conn.ts" and r["duration"]["column"] == "conn.duration"
    assert r["label"]["column"] == "x.attack" and r["label"]["status"] == "suffix"
    # `type_of_attack` also ends in `_attack`: with a prefixed label that is ambiguous and must be reported, not guessed
    assert resolve_columns(["ts", "x.attack", "type_of_attack"])["label"]["status"] == "ambiguous"
    amb = resolve_columns(["a.duration", "b.duration", "ts", "attack"])
    assert amb["duration"]["status"] == "ambiguous" and amb["duration"]["column"] is None


def test_override_and_required_failure():
    r = resolve_columns(["t", "lbl"], {"ts": "t", "label": "lbl"})
    assert require(r) == {"ts": "t", "label": "lbl"}
    with pytest.raises(ValueError):
        resolve_columns(["t"], {"ts": "nope"})
    with pytest.raises(ValueError, match="Cannot resolve required"):
        require(resolve_columns(["foo", "bar"]))


# ------------------------------------------------------------ parsing
def test_timestamp_and_label_parsing():
    assert parse_timestamp(pd.Series(["1700000000.5", "1700000001"])).tolist() == [1700000000.5, 1700000001.0]
    assert parse_timestamp(pd.Series(["1700000000000"])).iloc[0] == 1_700_000_000.0           # ms
    t = parse_timestamp(pd.Series(["2023-11-14 22:13:20", "garbage"]))
    assert t.iloc[0] == 1_700_000_000.0 and np.isnan(t.iloc[1])
    assert parse_label(pd.Series(["0", "1", "1"])).tolist() == [False, True, True]
    assert parse_label(pd.Series(["Benign", "Normal", "DDoS"])).tolist() == [False, False, True]


def test_inspect_schema_reports_resolution(raw):
    rep = inspect(raw, rows=2000)
    assert rep["resolution"]["ts"]["column"] == "ts"
    assert rep["resolution"]["label"]["column"] == "attack"
    assert rep["resolution"]["window_id"]["column"] == "window_id"


# ------------------------------------------------------------ preprocessing correctness
def test_row_conservation_and_labels(raw, processed):
    _, meta, df = processed
    raw_df = pd.read_csv(raw)
    r = meta["rows"]
    assert r["used"] + r["duplicates_dropped_per_chunk"] + r["ambiguous_dropped"] + \
        r["unparseable_timestamp_dropped"] == len(raw_df)
    keep = ~raw_df["label_source"].fillna("").str.startswith("ambiguous")
    assert r["ambiguous_dropped"] == (~keep).sum() > 0
    assert df["mal__n"].sum() == (raw_df[keep]["attack"] == 1).sum()
    assert df["ben__n"].sum() == (raw_df[keep]["attack"] == 0).sum()


def test_ambiguous_records_dropped_by_default_and_kept_on_request(raw, tmp_path):
    raw_df = pd.read_csv(raw)
    amb = raw_df["label_source"].fillna("").str.startswith("ambiguous")
    _, m_drop, d_drop = run_pre(raw, tmp_path, "drop", seed=1)
    _, m_keep, d_keep = run_pre(raw, tmp_path, "keep", seed=1, keep_ambiguous=True)
    assert m_drop["rows"]["ambiguous_dropped"] == amb.sum() and m_keep["rows"]["ambiguous_dropped"] == 0
    assert set(m_drop["rows"]["ambiguous_by_reason"]) <= {"ambiguous_no_window", "ambiguous_responder"}
    assert d_keep["ben__n"].sum() - d_drop["ben__n"].sum() == amb.sum()      # they would have been counted benign
    assert d_keep["mal__n"].sum() == d_drop["mal__n"].sum()


def test_dedupe_removes_exact_copies_but_keeps_distinct_twin_records(tmp_path):
    from data_pipeline.columns import resolve_columns as rc
    from data_pipeline.preprocess import dedupe
    cols = {k: v["column"] for k, v in rc(REAL_IOT_SFC_COLUMNS).items() if v["column"]}
    base = {c: None for c in REAL_IOT_SFC_COLUMNS}
    a = dict(base, ts=1.0, uid="C1", log_type="conn", sensor_ip="s", orig_h="h", orig_p=5, resp_h="r", resp_p=53)
    b = dict(a, log_type="dns")                       # same ts/uid/5-tuple, different record
    df = pd.DataFrame([a, a, b])
    out = dedupe(df, cols)
    assert len(out) == 2 and set(out["log_type"]) == {"conn", "dns"}


def test_chunk_size_invariance(raw, processed, tmp_path):
    _, _, small = processed
    _, _, big = run_pre(raw, tmp_path, "big", chunksize=10_000_000, seed=1)
    cols = [c for c in small.columns if c.startswith(("ben__", "mal__"))] + ["window_id", "attack_type", "split"]
    pd.testing.assert_frame_equal(small[cols].reset_index(drop=True), big[cols].reset_index(drop=True))


def test_timestamps_labels_and_order_preserved(processed):
    _, meta, df = processed
    assert df["window_id"].is_monotonic_increasing and df["ts_start"].is_monotonic_increasing
    assert df["ts_start"].iloc[0] == pytest.approx(meta["t0"])
    types = set(df["attack_type"]) - {"none"}
    assert {"httpflood", "synflood", "slowloris", "udpflood", "hydrabruteforce", "scanning"} <= types


def test_missing_values_handled(processed):
    _, _, df = processed
    assert np.isfinite(df.select_dtypes("number").to_numpy()).all()
    assert (df["ben__cnt_dur"] <= df["ben__n"]).all()           # duration NaNs counted, not zero-filled


def test_duplicates_removed(tmp_path):
    raw = make_zeek_csv(tmp_path / "d.csv", seed=3, session_s=40, gap_s=40, duplicates=True)
    _, meta, _ = run_pre(raw, tmp_path, "d", chunksize=10_000_000)
    assert meta["rows"]["duplicates_dropped_per_chunk"] >= 30


def test_string_timestamps_and_renamed_columns(tmp_path):
    raw = make_zeek_csv(tmp_path / "s.csv", seed=4, session_s=40, gap_s=40, ts_as_string=True,
                        rename={"ts": "timestamp", "attack": "is_attack"})
    _, meta, df = run_pre(raw, tmp_path, "s", chunksize=30_000)
    assert meta["column_resolution"]["ts"]["column"] == "timestamp"
    assert len(df) > 10


def test_missing_required_columns_fail_clearly(tmp_path):
    p = tmp_path / "bad.csv"
    pd.DataFrame({"a": [1, 2], "b": [3, 4]}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="Cannot resolve required"):
        preprocess(p, tmp_path / "o", metadata_dir=tmp_path / "m", splits_dir=tmp_path / "s")
    with pytest.raises(FileNotFoundError):
        preprocess(tmp_path / "nope.csv", tmp_path / "o")


# ------------------------------------------------------------ splits
def test_sessions_never_straddle_splits_and_all_splits_present(processed):
    _, _, df = processed
    assert (df.groupby("session_id")["split"].nunique() == 1).all()
    assert set(df["split"]) == {"train", "val", "test"}
    # every attack type with >= 3 sessions appears in test
    n_sess = df[df.session_class != "none"].groupby("session_class")["session_id"].nunique()
    for cls, n in n_sess.items():
        if n >= 3:
            assert "test" in set(df[df.session_class == cls]["split"]), cls


def test_split_reproducible_and_seed_sensitive(raw, tmp_path):
    _, _, a = run_pre(raw, tmp_path, "a", seed=5)
    _, _, b = run_pre(raw, tmp_path, "b", seed=5)
    _, _, c = run_pre(raw, tmp_path, "c", seed=6)
    assert a["split"].tolist() == b["split"].tolist()
    assert a["split"].tolist() != c["split"].tolist()


def test_holdout_attack_entirely_in_test(raw, tmp_path):
    _, _, df = run_pre(raw, tmp_path, "h", seed=1, holdout_attacks=["slowloris"])
    assert set(df[df.session_class == "slowloris"]["split"]) == {"test"}


def test_split_sessions_small_groups():
    sess = pd.DataFrame({"session_id": [0, 1, 2], "session_class": ["x", "y", "y"]})
    m = split_sessions(sess, 0)
    assert m[0] == "train"                       # singleton class stays in train
    assert sorted([m[1], m[2]]) == ["test", "train"]
    with pytest.raises(ValueError):
        split_sessions(sess, 0, ratios=(.5, .5, .5))


def test_scaler_fit_on_train_only(processed):
    from data_pipeline.features import features_from_stats
    _, meta, df = processed
    S = {s: (df[f"ben__{s}"] + df[f"mal__{s}"]).to_numpy() for s in STAT_NAMES}
    F = features_from_stats(S)
    tr = (df["split"] == "train").to_numpy()
    assert np.allclose(meta["scaler"]["lo"], np.quantile(F[tr], 0.01, axis=0))
    assert not np.allclose(meta["scaler"]["lo"], np.quantile(F, 0.01, axis=0))   # all-data fit would differ
    assert len(meta["scaler"]["lo"]) == len(FEATURE_NAMES)


def test_metadata_written(processed):
    out, meta, _ = processed
    saved = json.loads((out / "preprocess_config.json").read_text())
    assert saved["dataset"]["doi"] == "10.17632/j9xffc2psb.8" and saved["dataset"]["license"] == "CC BY 4.0"
    assert saved["capacity_records_per_window"] > 0


# ------------------------------------------------------------ dataset-backed environment
@pytest.mark.parametrize("mode", ["natural", "mixed"])
def test_dataset_env_api(processed, mode):
    out, _, _ = processed
    env = make_dataset_env(str(out), split="train", mode=mode, episode_length=40)
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (len(FEATURE_NAMES) + 5,) and env.observation_space.contains(obs)
    n = 0
    while True:
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        n += 1
        assert np.isfinite(r) and env.observation_space.contains(obs)
        if term or trunc:
            break
    assert n <= 40


def test_dataset_env_reproducible(processed):
    out, _, _ = processed
    def run(seed):
        env = make_dataset_env(str(out), split="val", mode="mixed", episode_length=30)
        env.reset(seed=seed)
        return [env.step(0)[1] for _ in range(5)]
    assert run(3) == run(3) and run(3) != run(4)


def test_mixed_mode_has_simultaneous_legit_and_malicious(processed):
    out, _, _ = processed
    env = make_dataset_env(str(out), split="train", mode="mixed", episode_length=60)
    both = 0
    for seed in range(5):
        env.reset(seed=seed)
        src = env.source
        both += sum(1 for w in src._plan if w.legit_volume > 0 and w.mal_volume > 0)
    assert both > 20


def test_dataset_observation_excludes_labels(processed):
    out, _, _ = processed
    env = make_dataset_env(str(out), split="train", mode="natural", episode_length=40)
    assert not any("label" in n or "attack" in n for n in env.feature_names)


def test_dataset_env_block_everything_loses_to_oracle(processed):
    out, _, _ = processed
    def total(policy):
        s = 0.0
        for seed in range(4):
            env = make_dataset_env(str(out), split="train", mode="mixed", episode_length=60)
            env.reset(seed=seed)
            while True:
                _, r, te, tr, _ = env.step(policy(env))
                s += r
                if te or tr:
                    break
        return s
    oracle = lambda e: int(np.argmax([e.peek_reward(a) for a in range(5)]))  # noqa: E731
    assert total(oracle) > total(lambda e: 2) + 5


def test_missing_processed_data_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Processed dataset not found"):
        make_dataset_env(str(tmp_path))


def test_official_windows_define_sessions(raw, tmp_path):
    raw_df = pd.read_csv(raw)
    _, meta, df = run_pre(raw, tmp_path, "ow", seed=1)
    assert meta["official_windows_used"] == N_OFFICIAL_WINDOWS
    # back-to-back official windows of the same type are separate sessions
    att = df[(df.official_window >= 0) & (df.session_class != "none")]
    assert att["official_window"].nunique() == N_OFFICIAL_WINDOWS
    assert (att.groupby("official_window")["session_id"].nunique() == 1).all()
    assert (att.groupby("session_id")["official_window"].nunique() == 1).all()
    # heuristic-labelled scanning has no window id yet is still a malicious session
    assert "scanning" in set(df["session_class"])
    assert (raw_df[raw_df.label_source == "scan_heuristic"]["window_id"].isna()).all()


def test_dns_rows_with_empty_connection_fields_are_handled(processed):
    _, _, df = processed
    assert np.isfinite(df.select_dtypes("number").to_numpy()).all()
    assert (df["ben__n"] > df["ben__cnt_dur"]).any()       # many records have no duration (dns.log)


def test_every_real_attack_type_has_specific_traits_not_the_default():
    from environment.attack_traits import DEFAULT_TRAITS, normalize_label, traits_for
    assert len(REAL_ATTACK_WINDOWS) == 14 and sum(REAL_ATTACK_WINDOWS.values()) == 302
    for name in REAL_ATTACK_WINDOWS:
        assert traits_for(normalize_label(name)) != DEFAULT_TRAITS, name
        assert traits_for(name) == traits_for(normalize_label(name))
    assert traits_for("synFlood").challenge_eff == 0.0
    assert traits_for("slowloris").rate_limit_eff < traits_for("HttpFlood").rate_limit_eff


def test_local_csvs_ignores_the_data_dictionary(tmp_path):
    from data_pipeline.download import local_csvs
    (tmp_path / "iot_dataset_v7.csv").write_text("a\n1\n")
    (tmp_path / "data_dictionary_v7.csv").write_text("col,desc\n")
    assert [p.name for p in local_csvs(tmp_path)] == ["iot_dataset_v7.csv"]


def test_only_attack_types_restricts_overlay_and_rejects_overlap(processed):
    out, _, _ = processed
    from environment.dataset_source import DatasetWindowSource
    src = DatasetWindowSource(str(out), split="train", mode="mixed", episode_length=40, only_attack_types=["synflood"])
    classes = {src._sess_cls[idx[0]] for idx in src._attack_sessions.values()}
    assert classes == {"synflood"}
    src2 = DatasetWindowSource(str(out), split="train", mode="mixed", episode_length=40, holdout_attack_types=["synflood"])
    assert "synflood" not in {src2._sess_cls[idx[0]] for idx in src2._attack_sessions.values()}
    with pytest.raises(ValueError):
        DatasetWindowSource(str(out), split="train", mode="mixed", holdout_attack_types=["synflood"],
                            only_attack_types=["synflood"])
