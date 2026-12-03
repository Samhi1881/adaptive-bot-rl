"""Window sufficient statistics and the observable feature vector derived from them.

Each time window stores additive statistics separately for benign (`ben__*`) and
malicious (`mal__*`) records. Natural windows use ben + mal. Controlled mixed
scenarios combine the benign part of one window with the malicious part of
another, which is why the statistics are kept separate.

n_src / n_dport (unique counts) are only approximately additive: benign and
malicious source sets are assumed disjoint within a window.
"""
from __future__ import annotations

from typing import Dict

import numpy as np

STAT_NAMES = ["n", "n_src", "n_dport",
              "cnt_dur", "s_dur", "cnt_ob", "s_ob", "cnt_rb", "s_rb", "cnt_op", "s_op",
              "tcp", "udp", "s0", "rej", "http", "mqtt", "ssh", "dns", "ssl"]

FEATURE_NAMES = ("log_records", "log_unique_src", "log_unique_dport", "src_per_record",
                 "mean_log_duration", "mean_log_orig_bytes", "mean_log_resp_bytes", "mean_log_orig_pkts",
                 "frac_tcp", "frac_udp", "frac_s0", "frac_rej", "frac_http", "frac_mqtt",
                 "frac_ssh", "frac_dns", "frac_ssl")


def features_from_stats(S: Dict[str, np.ndarray]) -> np.ndarray:
    """S maps each stat name to an array (N,) of TOTAL (ben+mal) statistics -> (N, 17)."""
    n = np.maximum(S["n"], 1.0)
    mean = lambda s, c: S[s] / np.maximum(S[c], 1.0)  # noqa: E731
    cols = [
        np.log1p(S["n"]), np.log1p(S["n_src"]), np.log1p(S["n_dport"]), np.clip(S["n_src"] / n, 0, 1),
        mean("s_dur", "cnt_dur"), mean("s_ob", "cnt_ob"), mean("s_rb", "cnt_rb"), mean("s_op", "cnt_op"),
        S["tcp"] / n, S["udp"] / n, S["s0"] / n, S["rej"] / n,
        S["http"] / n, S["mqtt"] / n, S["ssh"] / n, S["dns"] / n, S["ssl"] / n,
    ]
    return np.stack(cols, axis=-1)
